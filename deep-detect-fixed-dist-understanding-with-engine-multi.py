import argparse
import json
import os
import shutil
import sys
import time
from collections import defaultdict, deque

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tkinter as tk
from PIL import Image, ImageTk, ImageDraw, ImageFont
from ultralytics import YOLO

from depth_anything_v2.dpt import DepthAnythingV2


FONT = None
FONT_SMALL = None

MIN_MASK_PIXELS = 40
PERSON_ERODE_ITERS = 2
DEFAULT_ERODE_ITERS = 1


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-object depth comparison")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--source", type=str, default="0", help="Camera index like 0/1, video path, or RTSP URL")

    parser.add_argument("--detector-model", type=str, required=True, help="Detector .pt or .engine path")
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--yolo-conf", type=float, default=0.35)

    parser.add_argument("--depth-model", type=str, required=True, help="Depth model .pth/.pt or .engine path")
    parser.add_argument("--depth-encoder", type=str, default="vitb", choices=["vits", "vitb", "vitl", "vitg"])
    parser.add_argument("--depth-input-size", type=int, default=448)

    parser.add_argument("--mapping-file", type=str, default=None)
    parser.add_argument("--depth-order", type=str, default="higher-closer", choices=["higher-closer", "higher-farther"])
    parser.add_argument("--depth-margin", type=float, default=0.05)
    parser.add_argument("--smooth-window", type=int, default=7)
    parser.add_argument("--frame-skip", type=int, default=1)

    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--torch-compile", action="store_true")
    return parser.parse_args()


def infer_backend(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".engine":
        return "engine"
    if ext in [".pt", ".pth"]:
        return "pt"
    raise ValueError(f"Unsupported model extension: {path}")


def open_source(source: str):
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source)


def center_of_box(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def colorize_depth(depth_u8: np.ndarray) -> np.ndarray:
    depth_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)


def draw_mask_overlay(base_rgb: np.ndarray, mask_np: np.ndarray, color, alpha: float = 0.20) -> np.ndarray:
    if mask_np is None:
        return base_rgb
    out = base_rgb.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    mask_bool = mask_np.astype(bool)
    out[mask_bool] = out[mask_bool] * (1.0 - alpha) + color_arr * alpha
    return out.astype(np.uint8)


def draw_labeled_box(draw: ImageDraw.ImageDraw, box, label: str, color, offset_x: int = 0, width: int = 2):
    x1, y1, x2, y2 = box
    x1 += offset_x
    x2 += offset_x
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

    label_w = max(60, 8 + len(label) * 7)
    draw.rectangle([x1, max(0, y1 - 18), x1 + label_w, y1], fill=color)
    draw.text((x1 + 4, max(0, y1 - 15)), label, fill=(0, 0, 0), font=FONT_SMALL)


def draw_text_panel(draw: ImageDraw.ImageDraw, lines):
    panel_h = 18 * len(lines) + 12
    draw.rectangle([8, 8, 640, 8 + panel_h], fill=(0, 0, 0))
    y = 12
    for line in lines[:10]:
        draw.text((16, y), line, fill=(255, 255, 255), font=FONT_SMALL)
        y += 16


def pad_cell(text: str, width: int) -> str:
    text = str(text)
    if len(text) > width:
        return text[: max(0, width - 1)] + "…"
    return text.ljust(width)


def build_terminal_table(header_lines, rows):
    term_width = shutil.get_terminal_size((120, 40)).columns
    col1 = 22
    col2 = max(20, min(28, term_width // 4))
    col3 = 12
    col4 = 10
    col5 = 10
    col6 = 10

    sep = (
        "+"
        + "-" * (col1 + 2)
        + "+"
        + "-" * (col2 + 2)
        + "+"
        + "-" * (col3 + 2)
        + "+"
        + "-" * (col4 + 2)
        + "+"
        + "-" * (col5 + 2)
        + "+"
        + "-" * (col6 + 2)
        + "+"
    )

    lines = ["[2J[H"]
    lines.extend(header_lines)
    lines.append("")
    lines.append(sep)
    lines.append(
        f"| {pad_cell('Group/Anchor', col1)} | {pad_cell('Target', col2)} | {pad_cell('Relation', col3)} | {pad_cell('Gap', col4)} | {pad_cell('A depth', col5)} | {pad_cell('T depth', col6)} |"
    )
    lines.append(sep)

    if not rows:
        lines.append(
            f"| {pad_cell('No active comparisons', col1)} | {pad_cell('', col2)} | {pad_cell('', col3)} | {pad_cell('', col4)} | {pad_cell('', col5)} | {pad_cell('', col6)} |"
        )
    else:
        for row in rows[:20]:
            lines.append(
                f"| {pad_cell(row['anchor'], col1)} | {pad_cell(row['target'], col2)} | {pad_cell(row['relation'], col3)} | {pad_cell(row['gap'], col4)} | {pad_cell(row['anchor_depth'], col5)} | {pad_cell(row['target_depth'], col6)} |"
            )

    lines.append(sep)
    return "\n".join(lines)


def print_terminal_table(header_lines, rows):
    sys.stdout.write(build_terminal_table(header_lines, rows))
    sys.stdout.flush()


def smooth_depth(histories, key: str, value: float, window: int):
    if value is None:
        return None
    if key not in histories:
        histories[key] = deque(maxlen=window)
    histories[key].append(value)
    return float(np.median(np.array(histories[key], dtype=np.float32)))


def relation_from_delta(delta, depth_order, margin):
    if depth_order == "higher-closer":
        if delta < -margin:
            return "behind"
        if delta > margin:
            return "in_front"
        return "similar"
    else:
        if delta > margin:
            return "behind"
        if delta < -margin:
            return "in_front"
        return "similar"


def trt_dtype_to_torch(dtype):
    import tensorrt as trt

    mapping = {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int32: torch.int32,
        trt.int8: torch.int8,
        trt.bool: torch.bool,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported TensorRT dtype: {dtype}")
    return mapping[dtype]


class Detector:
    def __init__(self, model_path: str, device: str, imgsz: int, conf: float):
        self.model = YOLO(model_path)
        self.device = device
        self.imgsz = imgsz
        self.conf = conf

        names = self.model.names if hasattr(self.model, "names") else {}
        if isinstance(names, list):
            self.names = {i: n for i, n in enumerate(names)}
        else:
            self.names = names

    def predict(self, frame_bgr: np.ndarray, class_filter=None):
        return self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=class_filter,
            verbose=False,
            device=0 if self.device == "cuda" else "cpu",
        )[0]


class PTDepthModel:
    def __init__(self, checkpoint_path: str, encoder: str, device: str, use_fp16: bool, use_channels_last: bool, use_torch_compile: bool):
        model_configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
            "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
        }

        self.device = device
        self.use_fp16 = use_fp16
        self.use_channels_last = use_channels_last

        self.model = DepthAnythingV2(**model_configs[encoder])
        self.model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        self.model = self.model.to(device).eval()

        if use_channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)

        if use_torch_compile and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
            except Exception as exc:
                print(f"torch.compile skipped: {exc}")

    @torch.no_grad()
    def infer(self, raw_bgr_frame: np.ndarray, input_size: int):
        image, (h, w) = self.model.image2tensor(raw_bgr_frame, input_size)

        if self.use_channels_last:
            image = image.contiguous(memory_format=torch.channels_last)

        if self.use_fp16:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                depth = self.model.forward(image)
                depth = F.interpolate(depth[:, None], size=(h, w), mode="bilinear", align_corners=True)[0, 0]
        else:
            depth = self.model.forward(image)
            depth = F.interpolate(depth[:, None], size=(h, w), mode="bilinear", align_corners=True)[0, 0]

        raw_depth_gpu = depth
        depth_vis = depth - depth.min()
        depth_vis = depth_vis / (depth_vis.max() + 1e-8)
        depth_u8 = (depth_vis * 255.0).clamp(0, 255).to(torch.uint8).cpu().numpy()
        return raw_depth_gpu, depth_u8


class TRTDepthModel:
    def __init__(self, engine_path: str, device: str):
        import tensorrt as trt

        self.device = device
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        with open(engine_path, "rb") as f:
            engine_data = f.read()

        self.engine = self.runtime.deserialize_cuda_engine(engine_data)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create TensorRT execution context")

        self.input_names = []
        self.output_names = []

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        if len(self.input_names) != 1 or len(self.output_names) != 1:
            raise RuntimeError("This generic TensorRT wrapper expects exactly 1 input and 1 output")

        self.input_name = self.input_names[0]
        self.output_name = self.output_names[0]
        self.input_dtype = trt_dtype_to_torch(self.engine.get_tensor_dtype(self.input_name))
        self.output_dtype = trt_dtype_to_torch(self.engine.get_tensor_dtype(self.output_name))

    def _prepare_input(self, raw_bgr_frame: np.ndarray, input_h: int, input_w: int):
        h0, w0 = raw_bgr_frame.shape[:2]
        image = cv2.cvtColor(raw_bgr_frame, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (input_w, input_h), interpolation=cv2.INTER_CUBIC)
        image = image.astype(np.float32) / 255.0
        image = (image - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = np.transpose(image, (2, 0, 1))[None]
        tensor = torch.from_numpy(image).to(self.device, dtype=self.input_dtype, non_blocking=True)
        return tensor, (h0, w0)

    @torch.no_grad()
    def infer(self, raw_bgr_frame: np.ndarray, input_size: int):
        input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        if -1 in input_shape:
            n, c, h, w = 1, 3, input_size, input_size
            self.context.set_input_shape(self.input_name, (n, c, h, w))
        else:
            n, c, h, w = input_shape

        inp, (orig_h, orig_w) = self._prepare_input(raw_bgr_frame, h, w)
        self.context.set_tensor_address(self.input_name, inp.data_ptr())

        out_shape = tuple(self.context.get_tensor_shape(self.output_name))
        out = torch.empty(out_shape, device=self.device, dtype=self.output_dtype)
        self.context.set_tensor_address(self.output_name, out.data_ptr())

        ok = self.context.execute_async_v3(stream_handle=torch.cuda.current_stream().cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")

        if out.ndim == 4:
            depth = out[0, 0]
        elif out.ndim == 3:
            depth = out[0]
        elif out.ndim == 2:
            depth = out
        else:
            raise RuntimeError(f"Unsupported TensorRT output dims: {out.shape}")

        depth = F.interpolate(depth[None, None].float(), size=(orig_h, orig_w), mode="bilinear", align_corners=True)[0, 0]
        raw_depth_gpu = depth
        depth_vis = depth - depth.min()
        depth_vis = depth_vis / (depth_vis.max() + 1e-8)
        depth_u8 = (depth_vis * 255.0).clamp(0, 255).to(torch.uint8).cpu().numpy()
        return raw_depth_gpu, depth_u8


def resize_mask_gpu(mask_t: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    if mask_t.dtype != torch.float32:
        mask_t = mask_t.float()
    mask_t = F.interpolate(mask_t[None, None], size=(out_h, out_w), mode="nearest")[0, 0]
    return mask_t > 0.5


def binary_erosion_gpu(mask_bool: torch.Tensor, kernel_size: int = 5, iters: int = 1) -> torch.Tensor:
    x = mask_bool.float()[None, None]
    pad = kernel_size // 2
    for _ in range(iters):
        x = 1.0 - F.max_pool2d(1.0 - x, kernel_size=kernel_size, stride=1, padding=pad)
        x = (x > 0.5).float()
    return x[0, 0] > 0.5


def focus_mask_gpu(mask_bool: torch.Tensor, box, cls_name: str) -> torch.Tensor:
    x1, y1, x2, y2 = box
    h, w = mask_bool.shape
    focus = torch.zeros_like(mask_bool, dtype=torch.bool)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    if cls_name.lower() == "person":
        fx1 = int(x1 + 0.25 * bw)
        fx2 = int(x1 + 0.75 * bw)
        fy1 = int(y1 + 0.30 * bh)
        fy2 = int(y1 + 0.85 * bh)
    else:
        fx1 = int(x1 + 0.20 * bw)
        fx2 = int(x1 + 0.80 * bw)
        fy1 = int(y1 + 0.15 * bh)
        fy2 = int(y1 + 0.90 * bh)

    fx1 = max(0, min(w - 1, fx1))
    fx2 = max(0, min(w, fx2))
    fy1 = max(0, min(h - 1, fy1))
    fy2 = max(0, min(h, fy2))
    focus[fy1:fy2, fx1:fx2] = True
    return mask_bool & focus


def box_focus_mask_gpu(shape_hw, box, cls_name: str, device: str) -> torch.Tensor:
    h, w = shape_hw
    mask = torch.zeros((h, w), dtype=torch.bool, device=device)
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    if cls_name.lower() == "person":
        fx1 = int(x1 + 0.25 * bw)
        fx2 = int(x1 + 0.75 * bw)
        fy1 = int(y1 + 0.30 * bh)
        fy2 = int(y1 + 0.85 * bh)
    else:
        fx1 = int(x1 + 0.20 * bw)
        fx2 = int(x1 + 0.80 * bw)
        fy1 = int(y1 + 0.15 * bh)
        fy2 = int(y1 + 0.90 * bh)

    fx1 = max(0, min(w - 1, fx1))
    fx2 = max(0, min(w, fx2))
    fy1 = max(0, min(h - 1, fy1))
    fy2 = max(0, min(h, fy2))
    mask[fy1:fy2, fx1:fx2] = True
    return mask


def depth_from_detection(raw_depth_gpu: torch.Tensor, det_item: dict):
    cls_name = det_item["cls_name"]

    if det_item.get("mask_gpu") is not None:
        mask = focus_mask_gpu(det_item["mask_gpu"], det_item["box"], cls_name)
        iters = PERSON_ERODE_ITERS if cls_name.lower() == "person" else DEFAULT_ERODE_ITERS
        mask = binary_erosion_gpu(mask, kernel_size=5, iters=iters)
    else:
        mask = box_focus_mask_gpu(raw_depth_gpu.shape, det_item["box"], cls_name, raw_depth_gpu.device)

    pixel_count = int(mask.sum().item())
    if pixel_count < MIN_MASK_PIXELS:
        return None, None

    vals = raw_depth_gpu[mask]
    if vals.numel() == 0:
        return None, None

    return torch.median(vals).item(), mask


def resolve_class_token(token, detector_names):
    if isinstance(token, int):
        if token not in detector_names:
            raise ValueError(f"Class id {token} not found in detector names")
        return token, str(detector_names[token])

    token_l = str(token).lower().strip()
    for cls_id, cls_name in detector_names.items():
        if str(cls_name).lower() == token_l:
            return int(cls_id), str(cls_name)

    raise ValueError(f"Class name '{token}' not found in detector names")


def load_mapping(mapping_file, detector_names):
    if mapping_file is None:
        data = {"groups": [{"name": "default", "classes": ["person", "bottle"]}]}
    else:
        with open(mapping_file, "r", encoding="utf-8") as f:
            data = json.load(f)

    groups_in = data["groups"] if isinstance(data, dict) and "groups" in data else data
    groups = []
    all_class_ids = set()

    for idx, group in enumerate(groups_in):
        name = group.get("name", f"group_{idx+1}")
        classes = group.get("classes", [])
        if len(classes) < 2:
            continue

        class_ids = []
        class_names = []
        for token in classes:
            cls_id, cls_name = resolve_class_token(token, detector_names)
            class_ids.append(cls_id)
            class_names.append(cls_name)
            all_class_ids.add(cls_id)

        groups.append({
            "name": name,
            "class_ids": class_ids,
            "class_names": class_names,
        })

    return groups, sorted(all_class_ids)


def parse_detections_gpu(result, frame_h: int, frame_w: int, detector_names):
    items = []
    if result.boxes is None:
        return items

    masks = result.masks.data if result.masks is not None else None

    for i in range(len(result.boxes)):
        cls_id = int(result.boxes.cls[i].item())
        conf = float(result.boxes.conf[i].item())
        x1, y1, x2, y2 = result.boxes.xyxy[i].tolist()
        box = (int(x1), int(y1), int(x2), int(y2))

        mask_gpu = None
        if masks is not None:
            mask_gpu = resize_mask_gpu(masks[i], frame_h, frame_w)

        cls_name = str(detector_names.get(cls_id, cls_id))
        items.append({
            "det_index": i,
            "cls_id": cls_id,
            "cls_name": cls_name,
            "conf": conf,
            "box": box,
            "mask_gpu": mask_gpu,
        })

    return items


def assign_instance_indices(items):
    by_cls = defaultdict(list)
    for item in items:
        by_cls[item["cls_id"]].append(item)

    for cls_id, dets in by_cls.items():
        dets.sort(key=lambda d: center_of_box(d["box"])[0])
        for idx, d in enumerate(dets, start=1):
            d["instance_idx"] = idx
            d["instance_key"] = f"{d['cls_name']}#{idx}"

    return by_cls


def pair_group_items(by_cls, group):
    anchor_cls = group["class_ids"][0]
    anchors = by_cls.get(anchor_cls, [])
    used = {cls_id: set() for cls_id in group["class_ids"][1:]}
    bundles = []

    for anchor in anchors:
        ax, ay = center_of_box(anchor["box"])
        matches = []

        for cls_id in group["class_ids"][1:]:
            candidates = [d for d in by_cls.get(cls_id, []) if d["instance_key"] not in used[cls_id]]
            if not candidates:
                matches.append(None)
                continue

            def score(c):
                cx, cy = center_of_box(c["box"])
                dist = (cx - ax) ** 2 + (cy - ay) ** 2
                return dist - 1000.0 * c["conf"]

            chosen = min(candidates, key=score)
            used[cls_id].add(chosen["instance_key"])
            matches.append(chosen)

        bundles.append({
            "group_name": group["name"],
            "anchor": anchor,
            "matches": matches,
        })

    return bundles


def build_depth_backend(args):
    backend = infer_backend(args.depth_model)
    if backend == "pt":
        return PTDepthModel(args.depth_model, args.depth_encoder, args.device, args.fp16, args.channels_last, args.torch_compile), backend
    return TRTDepthModel(args.depth_model, args.device), backend


def main():
    global FONT, FONT_SMALL

    args = parse_args()

    if args.device != "cuda":
        raise RuntimeError("Use --device cuda for GPU execution.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available.")

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    detector = Detector(args.detector_model, args.device, args.yolo_imgsz, args.yolo_conf)
    groups, class_filter = load_mapping(args.mapping_file, detector.names)
    depth_model, depth_backend = build_depth_backend(args)

    print(f"Detector: {args.detector_model} ({infer_backend(args.detector_model)})")
    print(f"Depth:    {args.depth_model} ({depth_backend})")
    print(f"Groups:   {[g['name'] for g in groups]}")

    root = tk.Tk()
    root.title("Multi-object depth comparison")
    panel = tk.Label(root)
    panel.pack()

    try:
        FONT = ImageFont.truetype("arial.ttf", 16)
        FONT_SMALL = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        FONT = ImageFont.load_default()
        FONT_SMALL = ImageFont.load_default()

    running = {"value": True}

    def stop_app(event=None):
        running["value"] = False
        try:
            root.quit()
            root.destroy()
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", stop_app)
    root.bind("<q>", stop_app)
    root.bind("<Escape>", stop_app)

    cap = open_source(args.source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError("Could not open source")

    depth_histories = {}
    frame_id = 0

    def update_frame():
        nonlocal frame_id

        if not running["value"]:
            return

        ok, frame_bgr = cap.read()
        if not ok:
            root.after(1, update_frame)
            return

        frame_id += 1
        if args.frame_skip > 1 and (frame_id % args.frame_skip != 1):
            root.after(1, update_frame)
            return

        t0 = time.time()
        frame_h, frame_w = frame_bgr.shape[:2]

        det = detector.predict(frame_bgr, class_filter=class_filter)
        items = parse_detections_gpu(det, frame_h, frame_w, detector.names)
        by_cls = assign_instance_indices(items)

        raw_depth_gpu, depth_u8 = depth_model.infer(frame_bgr, args.depth_input_size)

        for item in items:
            raw_depth, clean_mask = depth_from_detection(raw_depth_gpu, item)
            item["clean_mask_gpu"] = clean_mask
            item["depth_raw"] = raw_depth
            item["depth"] = smooth_depth(depth_histories, item["instance_key"], raw_depth, args.smooth_window)

        bundles = []
        for g in groups:
            bundles.extend(pair_group_items(by_cls, g))

        comparison_rows = []
        comparison_logs = []

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        depth_rgb = colorize_depth(depth_u8)

        for item in items:
            color = (0, 255, 0) if item["cls_name"].lower() == "person" else (0, 180, 255)
            if item.get("clean_mask_gpu") is not None:
                mask_np = item["clean_mask_gpu"].detach().cpu().numpy().astype(np.uint8)
                rgb = draw_mask_overlay(rgb, mask_np, color=color, alpha=0.18)
                depth_rgb = draw_mask_overlay(depth_rgb, mask_np, color=color, alpha=0.18)

        combined = np.hstack([rgb, depth_rgb])
        pil_img = Image.fromarray(combined)
        draw = ImageDraw.Draw(pil_img)
        depth_x_offset = frame_w

        for item in items:
            color = (0, 255, 0) if item["cls_name"].lower() == "person" else (0, 180, 255)
            draw_labeled_box(draw, item["box"], item["instance_key"], color, offset_x=0)
            draw_labeled_box(draw, item["box"], item["instance_key"], color, offset_x=depth_x_offset)

        for bundle in bundles:
            anchor = bundle["anchor"]
            ax, ay = center_of_box(anchor["box"])

            for target in bundle["matches"]:
                if target is None:
                    continue

                tx, ty = center_of_box(target["box"])
                draw.line([(ax, ay), (tx, ty)], fill=(255, 255, 0), width=2)

                if anchor.get("depth") is None or target.get("depth") is None:
                    comparison_logs.append(
                        f"{bundle['group_name']}: {anchor['instance_key']} -> {target['instance_key']} | depth unavailable"
                    )
                    comparison_rows.append(
                        {
                            "anchor": f"{bundle['group_name']}:{anchor['instance_key']}",
                            "target": target["instance_key"],
                            "relation": "depth N/A",
                            "gap": "NA",
                            "anchor_depth": "NA" if anchor.get("depth") is None else f"{anchor['depth']:.4f}",
                            "target_depth": "NA" if target.get("depth") is None else f"{target['depth']:.4f}",
                        }
                    )
                    continue

                delta = target["depth"] - anchor["depth"]
                relation = relation_from_delta(delta, args.depth_order, args.depth_margin)
                gap = abs(delta)

                comparison_logs.append(
                    f"{bundle['group_name']}: {anchor['instance_key']} -> {target['instance_key']} | {relation} | gap={gap:.4f}"
                )

                comparison_rows.append(
                    {
                        "anchor": f"{bundle['group_name']}:{anchor['instance_key']}",
                        "target": target["instance_key"],
                        "relation": relation,
                        "gap": f"{gap:.4f}",
                        "anchor_depth": f"{anchor['depth']:.4f}",
                        "target_depth": f"{target['depth']:.4f}",
                    }
                )

        fps = 1.0 / max(time.time() - t0, 1e-6)
        top_lines = [
            f"src={args.source} | fps={fps:.1f}",
            f"det={os.path.basename(args.detector_model)} | depth={os.path.basename(args.depth_model)}",
            f"mapping={os.path.basename(args.mapping_file) if args.mapping_file else 'default'} | order={args.depth_order}",
        ] + comparison_logs[:7]

        draw_text_panel(draw, top_lines)

        terminal_header = [
            f"Source: {args.source}",
            f"Detector: {args.detector_model} | Depth: {args.depth_model}",
            f"Mapping: {args.mapping_file if args.mapping_file else 'default'} | FPS: {fps:.1f}",
        ]
        print_terminal_table(terminal_header, comparison_rows)

        photo = ImageTk.PhotoImage(pil_img)
        panel.configure(image=photo)
        panel.image = photo

        root.after(1, update_frame)

    try:
        update_frame()
        root.mainloop()
    finally:
        running["value"] = False
        cap.release()


if __name__ == "__main__":
    main()


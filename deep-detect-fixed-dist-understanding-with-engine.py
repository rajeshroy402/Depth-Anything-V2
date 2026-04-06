import argparse
import os
import time
from collections import deque
import tkinter as tk

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageTk, ImageDraw, ImageFont
from ultralytics import YOLO

from depth_anything_v2.dpt import DepthAnythingV2


# =========================================================
# ARGPARSE
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Person vs Bottle depth comparison")

    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Inference device")
    parser.add_argument("--cam-index", type=int, default=0, help="Webcam index")

    # Detector can be .pt or .engine
    parser.add_argument("--detector-model", type=str, required=True, help="Detector path (.pt or .engine)")
    parser.add_argument("--yolo-imgsz", type=int, default=640, help="YOLO input size")
    parser.add_argument("--yolo-conf", type=float, default=0.35, help="YOLO confidence threshold")

    # Depth can be .pth/.pt or .engine
    parser.add_argument("--depth-model", type=str, required=True, help="Depth model path (.pth/.pt or .engine)")
    parser.add_argument("--depth-encoder", type=str, default="vitb", choices=["vits", "vitb", "vitl", "vitg"], help="Required for PyTorch depth checkpoints")
    parser.add_argument("--depth-input-size", type=int, default=448, help="Depth input size for PT mode or dynamic TRT mode")

    # Behavior / stability
    parser.add_argument("--depth-order", type=str, default="higher-closer", choices=["higher-closer", "higher-farther"], help="Interpretation of larger depth values")
    parser.add_argument("--depth-margin", type=float, default=0.05, help="Margin before declaring front/behind")
    parser.add_argument("--smooth-window", type=int, default=7, help="Temporal smoothing window")
    parser.add_argument("--frame-skip", type=int, default=1, help="Process every Nth frame")

    # Performance
    parser.add_argument("--fp16", action="store_true", help="Use mixed precision where possible")
    parser.add_argument("--channels-last", action="store_true", help="Use channels_last memory format for PT depth")
    parser.add_argument("--torch-compile", action="store_true", help="Try torch.compile for PT depth")

    return parser.parse_args()


# =========================================================
# CONSTANTS
# =========================================================
PERSON_CLASS_ID = 0
BOTTLE_CLASS_ID = 39

PERSON_ERODE_ITERS = 2
BOTTLE_ERODE_ITERS = 1
MIN_PERSON_MASK_PIXELS = 300
MIN_BOTTLE_MASK_PIXELS = 50

FONT = None
FONT_SMALL = None


# =========================================================
# UTILS
# =========================================================
def infer_backend(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".engine":
        return "engine"
    if ext in [".pth", ".pt"]:
        return "pt"
    raise ValueError(f"Unsupported model extension for {path}")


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
    label_w = max(56, 8 + len(label) * 7)
    draw.rectangle([x1, max(0, y1 - 18), x1 + label_w, y1], fill=color)
    draw.text((x1 + 4, max(0, y1 - 15)), label, fill=(0, 0, 0), font=FONT_SMALL)


def draw_text_panel(draw: ImageDraw.ImageDraw, lines):
    panel_h = 18 * len(lines) + 12
    draw.rectangle([8, 8, 520, 8 + panel_h], fill=(0, 0, 0))
    y = 12
    for line in lines:
        draw.text((16, y), line, fill=(255, 255, 255), font=FONT_SMALL)
        y += 16


def smooth_value(history: deque, value):
    if value is None:
        return None
    history.append(value)
    return float(np.median(np.array(history, dtype=np.float32)))


# =========================================================
# PYTORCH DEPTH BACKEND
# =========================================================
class PTDepthModel:
    def __init__(self, checkpoint_path: str, encoder: str, device: str, use_fp16: bool, use_channels_last: bool, use_torch_compile: bool):
        self.device = device
        self.use_fp16 = use_fp16
        self.use_channels_last = use_channels_last

        model_configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
            "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
        }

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


# =========================================================
# TENSORRT DEPTH BACKEND
# =========================================================
class TRTDepthModel:
    """
    Generic 1-input / 1-output TensorRT engine wrapper for depth.
    Assumes NCHW input and output shaped like [1,1,H,W] or [1,H,W].
    """
    def __init__(self, engine_path: str, device: str):
        import tensorrt as trt

        self.trt = trt
        self.device = device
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
            raise RuntimeError("This generic wrapper expects exactly 1 input and 1 output tensor")

        self.input_name = self.input_names[0]
        self.output_name = self.output_names[0]

        self.input_dtype = trt_dtype_to_torch(self.engine.get_tensor_dtype(self.input_name))
        self.output_dtype = trt_dtype_to_torch(self.engine.get_tensor_dtype(self.output_name))

    def _prepare_input(self, raw_bgr_frame: np.ndarray, input_h: int, input_w: int):
        """
        Generic preprocessing for TensorRT depth engines.
        Uses fixed square-ish resize into engine input shape.
        If your engine was exported with different preprocessing, adjust here.
        """
        h0, w0 = raw_bgr_frame.shape[:2]
        image = cv2.cvtColor(raw_bgr_frame, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (input_w, input_h), interpolation=cv2.INTER_CUBIC)
        image = image.astype(np.float32) / 255.0
        image = (image - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = np.transpose(image, (2, 0, 1))[None]  # 1,C,H,W
        tensor = torch.from_numpy(image).to(self.device, dtype=self.input_dtype, non_blocking=True)
        return tensor, (h0, w0)

    @torch.no_grad()
    def infer(self, raw_bgr_frame: np.ndarray, input_size: int):
        # Infer input shape from engine
        input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        if -1 in input_shape:
            n, c, h, w = 1, 3, input_size, input_size
            self.context.set_input_shape(self.input_name, (n, c, h, w))
        else:
            n, c, h, w = input_shape

        inp, (orig_h, orig_w) = self._prepare_input(raw_bgr_frame, h, w)
        self.context.set_tensor_address(self.input_name, inp.data_ptr())

        out_shape = tuple(self.context.get_tensor_shape(self.output_name))
        if len(out_shape) == 0 or any(v < 0 for v in out_shape):
            raise RuntimeError(f"Invalid TensorRT output shape: {out_shape}")

        out = torch.empty(out_shape, device=self.device, dtype=self.output_dtype)
        self.context.set_tensor_address(self.output_name, out.data_ptr())

        stream = torch.cuda.current_stream().cuda_stream
        ok = self.context.execute_async_v3(stream_handle=stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")

        # output handling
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


# =========================================================
# DETECTOR
# =========================================================
class Detector:
    def __init__(self, model_path: str, device: str, imgsz: int, conf: float):
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.device = device
        self.imgsz = imgsz
        self.conf = conf

    def predict(self, frame_bgr: np.ndarray):
        return self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=[PERSON_CLASS_ID, BOTTLE_CLASS_ID],
            verbose=False,
            device=0 if self.device == "cuda" else "cpu",
        )[0]


# =========================================================
# GPU MASK / DEPTH HELPERS
# =========================================================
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


def choose_main_person(persons):
    if not persons:
        return None

    def area(item):
        x1, y1, x2, y2 = item["box"]
        return max(1, x2 - x1) * max(1, y2 - y1)

    return max(persons, key=area)


def choose_best_bottle(bottles, person_box):
    if not bottles:
        return None

    px1, py1, px2, py2 = person_box
    pcx = (px1 + px2) / 2
    pcy = (py1 + py2) / 2

    def score(item):
        x1, y1, x2, y2 = item["box"]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        area = max(1, x2 - x1) * max(1, y2 - y1)
        dist_x = abs(cx - pcx)
        dist_y = abs(cy - pcy)
        return item["conf"] * 1000 - dist_x - 0.35 * dist_y - 0.0005 * area

    return max(bottles, key=score)


def parse_segmentations_gpu(result, frame_h: int, frame_w: int):
    persons = []
    bottles = []

    if result.boxes is None or result.masks is None:
        return persons, bottles

    boxes = result.boxes
    masks = result.masks.data

    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        conf = float(boxes.conf[i].item())
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()

        mask_gpu = resize_mask_gpu(masks[i], frame_h, frame_w)

        item = {
            "box": (int(x1), int(y1), int(x2), int(y2)),
            "conf": conf,
            "mask_gpu": mask_gpu,
            "cls_id": cls_id,
        }

        if cls_id == PERSON_CLASS_ID:
            persons.append(item)
        elif cls_id == BOTTLE_CLASS_ID:
            bottles.append(item)

    return persons, bottles


def focus_person_mask_gpu(mask_bool: torch.Tensor, box) -> torch.Tensor:
    x1, y1, x2, y2 = box
    h, w = mask_bool.shape
    focus = torch.zeros_like(mask_bool, dtype=torch.bool)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    fx1 = int(x1 + 0.25 * bw)
    fx2 = int(x1 + 0.75 * bw)
    fy1 = int(y1 + 0.30 * bh)
    fy2 = int(y1 + 0.85 * bh)
    fx1 = max(0, min(w - 1, fx1))
    fx2 = max(0, min(w, fx2))
    fy1 = max(0, min(h - 1, fy1))
    fy2 = max(0, min(h, fy2))
    focus[fy1:fy2, fx1:fx2] = True
    return mask_bool & focus


def focus_bottle_mask_gpu(mask_bool: torch.Tensor, box) -> torch.Tensor:
    x1, y1, x2, y2 = box
    h, w = mask_bool.shape
    focus = torch.zeros_like(mask_bool, dtype=torch.bool)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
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


def mask_to_depth_value_gpu(depth_map_gpu: torch.Tensor, mask_bool: torch.Tensor, erode_iters: int, min_pixels: int):
    mask_bool = binary_erosion_gpu(mask_bool, kernel_size=5, iters=erode_iters)
    pixel_count = int(mask_bool.sum().item())
    if pixel_count < min_pixels:
        return None, None
    values = depth_map_gpu[mask_bool]
    if values.numel() == 0:
        return None, None
    return torch.median(values).item(), mask_bool


# =========================================================
# MAIN
# =========================================================
def build_depth_backend(args):
    depth_backend = infer_backend(args.depth_model)
    if depth_backend == "pt":
        return PTDepthModel(
            checkpoint_path=args.depth_model,
            encoder=args.depth_encoder,
            device=args.device,
            use_fp16=args.fp16,
            use_channels_last=args.channels_last,
            use_torch_compile=args.torch_compile,
        ), depth_backend
    return TRTDepthModel(args.depth_model, device=args.device), depth_backend


def main():
    global FONT, FONT_SMALL

    args = parse_args()

    if args.device != "cuda":
        raise RuntimeError("You asked for GPU-first. Use --device cuda.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available.")

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    detector = Detector(args.detector_model, args.device, args.yolo_imgsz, args.yolo_conf)
    depth_model, depth_backend = build_depth_backend(args)
    detector_backend = infer_backend(args.detector_model)

    print(f"Detector: {args.detector_model} ({detector_backend})")
    print(f"Depth:    {args.depth_model} ({depth_backend})")
    print(f"Depth order mode: {args.depth_order}")

    root = tk.Tk()
    root.title("Person vs Bottle Depth")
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

    cap = cv2.VideoCapture(args.cam_index)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    person_depth_hist = deque(maxlen=args.smooth_window)
    bottle_depth_hist = deque(maxlen=args.smooth_window)
    frame_id = {"value": 0}
    last_photo = {"value": None}

    def update_frame():
        if not running["value"]:
            return

        ok, frame_bgr = cap.read()
        if not ok:
            root.after(1, update_frame)
            return

        frame_id["value"] += 1
        if args.frame_skip > 1 and (frame_id["value"] % args.frame_skip != 1):
            root.after(1, update_frame)
            return

        t0 = time.time()
        frame_h, frame_w = frame_bgr.shape[:2]

        det = detector.predict(frame_bgr)
        persons, bottles = parse_segmentations_gpu(det, frame_h, frame_w)
        main_person = choose_main_person(persons)
        main_bottle = choose_best_bottle(bottles, main_person["box"]) if main_person else None

        raw_depth_gpu, depth_u8 = depth_model.infer(frame_bgr, args.depth_input_size)

        person_depth_raw = None
        bottle_depth_raw = None
        person_mask_clean_gpu = None
        bottle_mask_clean_gpu = None

        if main_person is not None:
            person_mask_focus = focus_person_mask_gpu(main_person["mask_gpu"], main_person["box"])
            person_depth_raw, person_mask_clean_gpu = mask_to_depth_value_gpu(
                raw_depth_gpu, person_mask_focus, PERSON_ERODE_ITERS, MIN_PERSON_MASK_PIXELS
            )

        if main_bottle is not None:
            bottle_mask_focus = focus_bottle_mask_gpu(main_bottle["mask_gpu"], main_bottle["box"])
            bottle_depth_raw, bottle_mask_clean_gpu = mask_to_depth_value_gpu(
                raw_depth_gpu, bottle_mask_focus, BOTTLE_ERODE_ITERS, MIN_BOTTLE_MASK_PIXELS
            )

        person_depth = smooth_value(person_depth_hist, person_depth_raw)
        bottle_depth = smooth_value(bottle_depth_hist, bottle_depth_raw)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        depth_rgb = colorize_depth(depth_u8)

        person_mask_np = None
        bottle_mask_np = None
        if person_mask_clean_gpu is not None:
            person_mask_np = person_mask_clean_gpu.detach().cpu().numpy().astype(np.uint8)
            rgb = draw_mask_overlay(rgb, person_mask_np, color=(0, 255, 0), alpha=0.18)
            depth_rgb = draw_mask_overlay(depth_rgb, person_mask_np, color=(0, 255, 0), alpha=0.18)

        if bottle_mask_clean_gpu is not None:
            bottle_mask_np = bottle_mask_clean_gpu.detach().cpu().numpy().astype(np.uint8)
            rgb = draw_mask_overlay(rgb, bottle_mask_np, color=(0, 180, 255), alpha=0.25)
            depth_rgb = draw_mask_overlay(depth_rgb, bottle_mask_np, color=(0, 180, 255), alpha=0.25)

        combined = np.hstack([rgb, depth_rgb])
        pil_img = Image.fromarray(combined)
        draw = ImageDraw.Draw(pil_img)
        depth_x_offset = frame_w

        if main_person is not None:
            draw_labeled_box(draw, main_person["box"], "person", (0, 255, 0), offset_x=0)
            draw_labeled_box(draw, main_person["box"], "person", (0, 255, 0), offset_x=depth_x_offset)

        if main_bottle is not None:
            draw_labeled_box(draw, main_bottle["box"], "bottle", (0, 180, 255), offset_x=0)
            draw_labeled_box(draw, main_bottle["box"], "bottle", (0, 180, 255), offset_x=depth_x_offset)

        if main_person is not None and main_bottle is not None:
            px1, py1, px2, py2 = main_person["box"]
            bx1, by1, bx2, by2 = main_bottle["box"]
            person_center = (int((px1 + px2) / 2), int((py1 + py2) / 2))
            bottle_center = (int((bx1 + bx2) / 2), int((by1 + by2) / 2))
            draw.line([person_center, bottle_center], fill=(255, 255, 0), width=2)

        relation = "Need person and bottle visible"
        gap_txt = "gap=NA"
        p_txt = "p=NA"
        b_txt = "b=NA"

        lines = [
            f"det={os.path.basename(args.detector_model)} | dep={os.path.basename(args.depth_model)}",
            f"order={args.depth_order} | margin={args.depth_margin:.3f}",
        ]

        if person_depth is not None:
            p_txt = f"p={person_depth:.4f}"
        if bottle_depth is not None:
            b_txt = f"b={bottle_depth:.4f}"

        if person_depth is not None and bottle_depth is not None:
            delta = bottle_depth - person_depth
            abs_gap = abs(delta)
            gap_txt = f"gap={abs_gap:.4f}"

            if args.depth_order == "higher-closer":
                if delta < -args.depth_margin:
                    relation = "Bottle behind"
                elif delta > args.depth_margin:
                    relation = "Bottle in front"
                else:
                    relation = "Similar depth"
            else:
                if delta > args.depth_margin:
                    relation = "Bottle behind"
                elif delta < -args.depth_margin:
                    relation = "Bottle in front"
                else:
                    relation = "Similar depth"
        else:
            if main_person is None:
                relation = "Person not detected"
            elif main_bottle is None:
                relation = "Bottle not detected"
            else:
                relation = "Depth unavailable"

        fps = 1.0 / max(time.time() - t0, 1e-6)
        lines.append(f"{p_txt} | {b_txt} | {gap_txt}")
        lines.append(f"{relation} | fps={fps:.1f}")
        draw_text_panel(draw, lines)

        # terminal logging every processed frame
        print(
            f"[{time.strftime('%H:%M:%S')}] {relation} | {p_txt} | {b_txt} | {gap_txt} | fps={fps:.1f}",
            flush=True,
        )

        photo = ImageTk.PhotoImage(pil_img)
        panel.configure(image=photo)
        panel.image = photo
        last_photo["value"] = photo

        root.after(1, update_frame)

    try:
        update_frame()
        root.mainloop()
    finally:
        running["value"] = False
        cap.release()


if __name__ == "__main__":
    main()

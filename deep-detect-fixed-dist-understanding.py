import argparse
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

    # Detection model
    parser.add_argument("--detector", type=str, default="yolov8s-seg.pt", help="YOLO segmentation model path/name")
    parser.add_argument("--yolo-imgsz", type=int, default=640, help="YOLO input size")
    parser.add_argument("--yolo-conf", type=float, default=0.35, help="YOLO confidence threshold")

    # Depth model
    parser.add_argument("--depth-encoder", type=str, default="vitb", choices=["vits", "vitb", "vitl", "vitg"], help="Depth Anything encoder")
    parser.add_argument("--depth-checkpoint", type=str, default=None, help="Path to checkpoint. If omitted, checkpoints/depth_anything_v2_<encoder>.pth is used")
    parser.add_argument("--depth-input-size", type=int, default=448, help="Depth model input size")

    # Behavior / stability
    parser.add_argument("--depth-order", type=str, default="higher-closer", choices=["higher-closer", "higher-farther"], help="Interpretation of larger depth values")
    parser.add_argument("--depth-margin", type=float, default=0.05, help="Margin before declaring front/behind")
    parser.add_argument("--smooth-window", type=int, default=7, help="Temporal smoothing window")
    parser.add_argument("--frame-skip", type=int, default=1, help="Process every Nth frame")

    # Performance
    parser.add_argument("--fp16", action="store_true", help="Use mixed precision")
    parser.add_argument("--channels-last", action="store_true", help="Use channels_last memory format")
    parser.add_argument("--torch-compile", action="store_true", help="Try torch.compile for depth model")

    return parser.parse_args()


# COCO class IDs
PERSON_CLASS_ID = 0
BOTTLE_CLASS_ID = 39

# Mask settings
PERSON_ERODE_ITERS = 2
BOTTLE_ERODE_ITERS = 1
MIN_PERSON_MASK_PIXELS = 300
MIN_BOTTLE_MASK_PIXELS = 50


# =========================================================
# DEPTH MODEL LOADING
# =========================================================
def build_depth_model(args):
    if args.device != "cuda":
        raise RuntimeError("This script is configured for GPU-first use. Pass --device cuda and ensure CUDA is available.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available.")

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
    }

    checkpoint = args.depth_checkpoint or f"checkpoints/depth_anything_v2_{args.depth_encoder}.pth"

    model = DepthAnythingV2(**model_configs[args.depth_encoder])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model = model.to(args.device).eval()

    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    if args.torch_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
        except Exception as exc:
            print(f"torch.compile skipped: {exc}")

    return model, checkpoint


# =========================================================
# GPU HELPERS
# =========================================================
@torch.no_grad()
def infer_depth_gpu(depth_model, raw_bgr_frame: np.ndarray, input_size: int, use_fp16: bool, use_channels_last: bool, device: str):
    """
    Returns:
        raw_depth_gpu: torch.Tensor [H, W] on GPU
        depth_u8_cpu: np.ndarray [H, W] uint8 for visualization
    """
    image, (h, w) = depth_model.image2tensor(raw_bgr_frame, input_size)

    if use_channels_last:
        image = image.contiguous(memory_format=torch.channels_last)

    if use_fp16:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            depth = depth_model.forward(image)
            depth = F.interpolate(
                depth[:, None],
                size=(h, w),
                mode="bilinear",
                align_corners=True,
            )[0, 0]
    else:
        depth = depth_model.forward(image)
        depth = F.interpolate(
            depth[:, None],
            size=(h, w),
            mode="bilinear",
            align_corners=True,
        )[0, 0]

    raw_depth_gpu = depth

    # normalize only for display
    depth_vis = depth - depth.min()
    depth_vis = depth_vis / (depth_vis.max() + 1e-8)
    depth_u8 = (depth_vis * 255.0).clamp(0, 255).to(torch.uint8).cpu().numpy()

    return raw_depth_gpu, depth_u8


def resize_mask_gpu(mask_t: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """
    mask_t: [Hm, Wm] tensor on GPU or CPU
    returns bool mask [H, W] on same device
    """
    if mask_t.dtype != torch.float32:
        mask_t = mask_t.float()
    mask_t = F.interpolate(mask_t[None, None], size=(out_h, out_w), mode="nearest")[0, 0]
    return mask_t > 0.5


def binary_erosion_gpu(mask_bool: torch.Tensor, kernel_size: int = 5, iters: int = 1) -> torch.Tensor:
    """
    GPU binary erosion using max-pooling on inverted mask.
    """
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
    masks = result.masks.data  # [N, Hm, Wm], usually on GPU if detector ran on GPU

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
    """
    Keep torso / central body region to avoid arms and edges.
    """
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
    """
    Keep central bottle area to reduce border contamination.
    """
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


def smooth_value(history: deque, value):
    if value is None:
        return None
    history.append(value)
    return float(np.median(np.array(history, dtype=np.float32)))


# =========================================================
# DISPLAY HELPERS
# =========================================================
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


def draw_labeled_box(draw: ImageDraw.ImageDraw, box, label: str, color, offset_x: int = 0, width: int = 3):
    x1, y1, x2, y2 = box
    x1 += offset_x
    x2 += offset_x

    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

    label_w = max(80, 10 + len(label) * 9)
    draw.rectangle([x1, max(0, y1 - 24), x1 + label_w, y1], fill=color)
    draw.text((x1 + 5, max(0, y1 - 20)), label, fill=(0, 0, 0), font=FONT_SMALL)


def draw_text_panel(draw: ImageDraw.ImageDraw, lines):
    panel_h = 28 * len(lines) + 20
    draw.rectangle([10, 10, 980, 10 + panel_h], fill=(0, 0, 0))
    y = 18
    for line in lines:
        draw.text((20, y), line, fill=(255, 255, 255), font=FONT)
        y += 26


# =========================================================
# MAIN
# =========================================================
def main():
    global FONT, FONT_SMALL

    args = parse_args()

    depth_model, checkpoint = build_depth_model(args)
    detector = YOLO(args.detector)

    print(f"Loaded detector: {args.detector}")
    print(f"Loaded depth checkpoint: {checkpoint}")
    print(f"Depth order mode: {args.depth_order}")

    root = tk.Tk()
    root.title("Person vs Bottle Depth")

    panel = tk.Label(root)
    panel.pack()

    try:
        FONT = ImageFont.truetype("arial.ttf", 20)
        FONT_SMALL = ImageFont.truetype("arial.ttf", 16)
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

        # -------------------------------------------------
        # 1) Segmentation detection on GPU
        # -------------------------------------------------
        det = detector.predict(
            source=frame_bgr,
            conf=args.yolo_conf,
            imgsz=args.yolo_imgsz,
            classes=[PERSON_CLASS_ID, BOTTLE_CLASS_ID],
            verbose=False,
            device=0,
        )[0]

        persons, bottles = parse_segmentations_gpu(det, frame_h, frame_w)
        main_person = choose_main_person(persons)
        main_bottle = choose_best_bottle(bottles, main_person["box"]) if main_person else None

        # -------------------------------------------------
        # 2) Depth inference on GPU
        # -------------------------------------------------
        raw_depth_gpu, depth_u8 = infer_depth_gpu(
            depth_model,
            frame_bgr,
            args.depth_input_size,
            args.fp16,
            args.channels_last,
            args.device,
        )

        # -------------------------------------------------
        # 3) Focused masks + GPU depth compare
        # -------------------------------------------------
        person_depth_raw = None
        bottle_depth_raw = None
        person_mask_clean_gpu = None
        bottle_mask_clean_gpu = None

        if main_person is not None:
            person_mask_focus = focus_person_mask_gpu(main_person["mask_gpu"], main_person["box"])
            person_depth_raw, person_mask_clean_gpu = mask_to_depth_value_gpu(
                raw_depth_gpu,
                person_mask_focus,
                erode_iters=PERSON_ERODE_ITERS,
                min_pixels=MIN_PERSON_MASK_PIXELS,
            )

        if main_bottle is not None:
            bottle_mask_focus = focus_bottle_mask_gpu(main_bottle["mask_gpu"], main_bottle["box"])
            bottle_depth_raw, bottle_mask_clean_gpu = mask_to_depth_value_gpu(
                raw_depth_gpu,
                bottle_mask_focus,
                erode_iters=BOTTLE_ERODE_ITERS,
                min_pixels=MIN_BOTTLE_MASK_PIXELS,
            )

        person_depth = smooth_value(person_depth_hist, person_depth_raw)
        bottle_depth = smooth_value(bottle_depth_hist, bottle_depth_raw)

        # -------------------------------------------------
        # 4) Visualization (CPU only for display)
        # -------------------------------------------------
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
            draw.line([person_center, bottle_center], fill=(255, 255, 0), width=3)

        # -------------------------------------------------
        # 5) Relation logic
        # -------------------------------------------------
        lines = [
            f"Detector: {args.detector}",
            f"Depth encoder: {args.depth_encoder}",
            f"Depth checkpoint: {checkpoint}",
            f"Depth order: {args.depth_order}",
            "Mode: relation only (not guaranteed meters)",
        ]

        if person_depth is not None:
            lines.append(f"Person depth: {person_depth:.4f}")
        else:
            lines.append("Person depth: unavailable")

        if bottle_depth is not None:
            lines.append(f"Bottle depth: {bottle_depth:.4f}")
        else:
            lines.append("Bottle depth: unavailable")

        if person_depth is not None and bottle_depth is not None:
            delta = bottle_depth - person_depth
            abs_gap = abs(delta)

            if args.depth_order == "higher-closer":
                # larger value means closer; smaller means farther
                if delta < -args.depth_margin:
                    relation = "Bottle is behind person"
                elif delta > args.depth_margin:
                    relation = "Bottle is in front of person"
                else:
                    relation = "Bottle is at similar depth to person"
            else:
                # larger value means farther; smaller means closer
                if delta > args.depth_margin:
                    relation = "Bottle is behind person"
                elif delta < -args.depth_margin:
                    relation = "Bottle is in front of person"
                else:
                    relation = "Bottle is at similar depth to person"

            lines.append(f"Depth gap: {abs_gap:.4f}")
            lines.append(f"Threshold margin: {args.depth_margin:.4f}")
            lines.append(relation)
        else:
            if main_person is None:
                lines.append("Person not detected")
            if main_bottle is None:
                lines.append("Bottle not detected")

        fps = 1.0 / max(time.time() - t0, 1e-6)
        lines.append(f"FPS: {fps:.1f}")

        draw_text_panel(draw, lines)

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

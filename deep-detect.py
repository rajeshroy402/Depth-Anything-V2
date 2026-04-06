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
# CONFIG
# =========================================================
DEVICE = "cuda"
DEPTH_ENCODER = "vitb"
DEPTH_INPUT_SIZE = 448                 # lower = faster, higher = more detail

YOLO_MODEL = "yolov8s-seg.pt"         # better than n-seg for this use case
YOLO_IMGSZ = 640
YOLO_CONF = 0.35

CAM_INDEX = 0
USE_FP16 = True
USE_TORCH_COMPILE = False             # set True only if stable on your system
USE_CHANNELS_LAST = True
WINDOW_TITLE = "Person vs Bottle Depth"
FRAME_SKIP = 1                        # 1 = every frame

# Logic tuning
DEPTH_MARGIN = 0.05                   # bigger margin reduces front/behind flips
SMOOTH_WINDOW = 7                     # number of frames for temporal smoothing
PERSON_ERODE_ITERS = 2
BOTTLE_ERODE_ITERS = 1
MIN_PERSON_MASK_PIXELS = 300
MIN_BOTTLE_MASK_PIXELS = 50

# COCO class IDs for YOLO
PERSON_CLASS_ID = 0
BOTTLE_CLASS_ID = 39

# =========================================================
# CHECKS
# =========================================================
assert torch.cuda.is_available(), "CUDA GPU not available."
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

# =========================================================
# LOAD DEPTH MODEL
# =========================================================
depth_model = DepthAnythingV2(
    encoder=DEPTH_ENCODER,
    features=128,
    out_channels=[96, 192, 384, 768],
)

depth_model.load_state_dict(
    torch.load(f"checkpoints/depth_anything_v2_{DEPTH_ENCODER}.pth", map_location="cpu")
)

depth_model = depth_model.to(DEVICE).eval()

if USE_CHANNELS_LAST:
    depth_model = depth_model.to(memory_format=torch.channels_last)

if USE_TORCH_COMPILE and hasattr(torch, "compile"):
    try:
        depth_model = torch.compile(depth_model, mode="reduce-overhead")
    except Exception as exc:
        print(f"torch.compile skipped: {exc}")

print(f"Loaded Depth Anything V2: {DEPTH_ENCODER}")

# =========================================================
# LOAD YOLO SEGMENTATION MODEL
# =========================================================
detector = YOLO(YOLO_MODEL)
print(f"Loaded detector: {YOLO_MODEL}")

# =========================================================
# TKINTER UI
# =========================================================
root = tk.Tk()
root.title(WINDOW_TITLE)

panel = tk.Label(root)
panel.pack()

running = True

try:
    font = ImageFont.truetype("arial.ttf", 20)
    font_small = ImageFont.truetype("arial.ttf", 16)
except Exception:
    font = ImageFont.load_default()
    font_small = ImageFont.load_default()


def stop_app(event=None):
    global running
    running = False
    try:
        root.quit()
        root.destroy()
    except Exception:
        pass


root.protocol("WM_DELETE_WINDOW", stop_app)
root.bind("<q>", stop_app)
root.bind("<Escape>", stop_app)

# =========================================================
# CAMERA
# =========================================================
cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

# =========================================================
# STATE
# =========================================================
frame_id = 0
last_photo = None
person_depth_hist = deque(maxlen=SMOOTH_WINDOW)
bottle_depth_hist = deque(maxlen=SMOOTH_WINDOW)

# =========================================================
# HELPERS
# =========================================================
@torch.no_grad()
def infer_depth_gpu(raw_bgr_frame: np.ndarray, input_size: int):
    """
    Returns:
        raw_depth_gpu: torch.Tensor [H, W] on GPU
        depth_u8_cpu:  np.ndarray [H, W] uint8 for visualization
    """
    image, (h, w) = depth_model.image2tensor(raw_bgr_frame, input_size)

    if USE_CHANNELS_LAST:
        image = image.contiguous(memory_format=torch.channels_last)

    if USE_FP16:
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


def colorize_depth(depth_u8: np.ndarray) -> np.ndarray:
    depth_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)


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


def parse_segmentations(result, frame_h: int, frame_w: int):
    persons = []
    bottles = []

    if result.boxes is None or result.masks is None:
        return persons, bottles

    boxes = result.boxes
    masks = result.masks.data  # [N, Hm, Wm]

    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        conf = float(boxes.conf[i].item())
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()

        mask = masks[i].detach().float().cpu().numpy()
        mask = cv2.resize(mask, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0.5).astype(np.uint8)

        item = {
            "box": (int(x1), int(y1), int(x2), int(y2)),
            "conf": conf,
            "mask": mask,
            "cls_id": cls_id,
        }

        if cls_id == PERSON_CLASS_ID:
            persons.append(item)
        elif cls_id == BOTTLE_CLASS_ID:
            bottles.append(item)

    return persons, bottles


def erode_mask(mask_np: np.ndarray, iters: int = 1) -> np.ndarray:
    kernel = np.ones((5, 5), np.uint8)
    return cv2.erode(mask_np.astype(np.uint8), kernel, iterations=iters)


def focus_person_mask(mask_np: np.ndarray, box) -> np.ndarray:
    """
    Keep mainly torso / central body region to avoid arms and edges.
    """
    x1, y1, x2, y2 = box
    h, w = mask_np.shape

    focus = np.zeros_like(mask_np, dtype=np.uint8)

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

    focus[fy1:fy2, fx1:fx2] = 1
    return (mask_np.astype(np.uint8) * focus).astype(np.uint8)


def focus_bottle_mask(mask_np: np.ndarray, box) -> np.ndarray:
    """
    Keep center area of bottle to reduce edge contamination.
    """
    x1, y1, x2, y2 = box
    h, w = mask_np.shape

    focus = np.zeros_like(mask_np, dtype=np.uint8)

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

    focus[fy1:fy2, fx1:fx2] = 1
    return (mask_np.astype(np.uint8) * focus).astype(np.uint8)


def mask_to_depth_value(depth_map_gpu: torch.Tensor, mask_np: np.ndarray, erode_iters: int, min_pixels: int):
    mask_np = erode_mask(mask_np, erode_iters)

    pixel_count = int(mask_np.sum())
    if pixel_count < min_pixels:
        return None, None

    mask_t = torch.from_numpy(mask_np.astype(bool)).to(depth_map_gpu.device)
    values = depth_map_gpu[mask_t]

    if values.numel() == 0:
        return None, None

    return torch.median(values).item(), mask_np


def smooth_value(history: deque, value):
    if value is None:
        return None
    history.append(value)
    return float(np.median(np.array(history, dtype=np.float32)))


def draw_labeled_box(draw: ImageDraw.ImageDraw, box, label: str, color, offset_x: int = 0, width: int = 3):
    x1, y1, x2, y2 = box
    x1 += offset_x
    x2 += offset_x

    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

    label_w = max(80, 10 + len(label) * 9)
    draw.rectangle([x1, max(0, y1 - 24), x1 + label_w, y1], fill=color)
    draw.text((x1 + 5, max(0, y1 - 20)), label, fill=(0, 0, 0), font=font_small)


def draw_mask_overlay(base_rgb: np.ndarray, mask_np: np.ndarray, color, alpha: float = 0.20) -> np.ndarray:
    if mask_np is None:
        return base_rgb

    out = base_rgb.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)

    mask_bool = mask_np.astype(bool)
    out[mask_bool] = out[mask_bool] * (1.0 - alpha) + color_arr * alpha
    return out.astype(np.uint8)


def draw_text_panel(draw: ImageDraw.ImageDraw, lines):
    panel_h = 28 * len(lines) + 20
    draw.rectangle([10, 10, 860, 10 + panel_h], fill=(0, 0, 0))
    y = 18
    for line in lines:
        draw.text((20, y), line, fill=(255, 255, 255), font=font)
        y += 26


# =========================================================
# MAIN LOOP
# =========================================================
def update_frame():
    global running, frame_id, last_photo

    if not running:
        return

    ok, frame_bgr = cap.read()
    if not ok:
        root.after(1, update_frame)
        return

    frame_id += 1
    if FRAME_SKIP > 1 and (frame_id % FRAME_SKIP != 1):
        root.after(1, update_frame)
        return

    t0 = time.time()
    frame_h, frame_w = frame_bgr.shape[:2]

    # -----------------------------------------------------
    # 1) Segmentation detection
    # -----------------------------------------------------
    det = detector.predict(
        source=frame_bgr,
        conf=YOLO_CONF,
        imgsz=YOLO_IMGSZ,
        classes=[PERSON_CLASS_ID, BOTTLE_CLASS_ID],
        verbose=False,
        device=0,
    )[0]

    persons, bottles = parse_segmentations(det, frame_h, frame_w)
    main_person = choose_main_person(persons)
    main_bottle = choose_best_bottle(bottles, main_person["box"]) if main_person else None

    # -----------------------------------------------------
    # 2) Depth inference
    # -----------------------------------------------------
    raw_depth_gpu, depth_u8 = infer_depth_gpu(frame_bgr, DEPTH_INPUT_SIZE)

    # -----------------------------------------------------
    # 3) Object-specific focused masks + depth values
    # -----------------------------------------------------
    person_depth_raw = None
    bottle_depth_raw = None
    person_mask_clean = None
    bottle_mask_clean = None

    if main_person is not None:
        focused_person_mask = focus_person_mask(main_person["mask"], main_person["box"])
        person_depth_raw, person_mask_clean = mask_to_depth_value(
            raw_depth_gpu,
            focused_person_mask,
            erode_iters=PERSON_ERODE_ITERS,
            min_pixels=MIN_PERSON_MASK_PIXELS,
        )

    if main_bottle is not None:
        focused_bottle_mask = focus_bottle_mask(main_bottle["mask"], main_bottle["box"])
        bottle_depth_raw, bottle_mask_clean = mask_to_depth_value(
            raw_depth_gpu,
            focused_bottle_mask,
            erode_iters=BOTTLE_ERODE_ITERS,
            min_pixels=MIN_BOTTLE_MASK_PIXELS,
        )

    person_depth = smooth_value(person_depth_hist, person_depth_raw)
    bottle_depth = smooth_value(bottle_depth_hist, bottle_depth_raw)

    # -----------------------------------------------------
    # 4) Prepare images
    # -----------------------------------------------------
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    depth_rgb = colorize_depth(depth_u8)

    if person_mask_clean is not None:
        rgb = draw_mask_overlay(rgb, person_mask_clean, color=(0, 255, 0), alpha=0.18)
        depth_rgb = draw_mask_overlay(depth_rgb, person_mask_clean, color=(0, 255, 0), alpha=0.18)

    if bottle_mask_clean is not None:
        rgb = draw_mask_overlay(rgb, bottle_mask_clean, color=(0, 180, 255), alpha=0.25)
        depth_rgb = draw_mask_overlay(depth_rgb, bottle_mask_clean, color=(0, 180, 255), alpha=0.25)

    combined = np.hstack([rgb, depth_rgb])
    pil_img = Image.fromarray(combined)
    draw = ImageDraw.Draw(pil_img)

    depth_x_offset = frame_w

    # -----------------------------------------------------
    # 5) Draw boxes and links
    # -----------------------------------------------------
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

    # -----------------------------------------------------
    # 6) Text logic
    # -----------------------------------------------------
    lines = [
        f"Detector: {YOLO_MODEL} | Depth: {DEPTH_ENCODER}",
        "Mode: relative depth (front/behind only, not guaranteed meters)",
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

        if delta > DEPTH_MARGIN:
            relation = "Bottle is behind person"
        elif delta < -DEPTH_MARGIN:
            relation = "Bottle is in front of person"
        else:
            relation = "Bottle is at similar depth to person"

        lines.append(f"Depth gap: {abs_gap:.4f}")
        lines.append(f"Threshold margin: {DEPTH_MARGIN:.4f}")
        lines.append(relation)
    else:
        if main_person is None:
            lines.append("Person not detected")
        if main_bottle is None:
            lines.append("Bottle not detected")

    fps = 1.0 / max(time.time() - t0, 1e-6)
    lines.append(f"FPS: {fps:.1f}")

    draw_text_panel(draw, lines)

    # -----------------------------------------------------
    # 7) Tkinter update
    # -----------------------------------------------------
    photo = ImageTk.PhotoImage(pil_img)
    panel.configure(image=photo)
    panel.image = photo
    last_photo = photo

    root.after(1, update_frame)


# =========================================================
# RUN
# =========================================================
try:
    update_frame()
    root.mainloop()
finally:
    running = False
    cap.release()


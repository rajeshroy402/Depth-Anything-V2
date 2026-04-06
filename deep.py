import time
import tkinter as tk

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageTk, ImageDraw

from depth_anything_v2.dpt import DepthAnythingV2

# =========================================================
# Settings
# =========================================================
DEVICE = "cuda"
ENCODER = "vitb"          # fastest among your current choice set
INPUT_SIZE = 448          # 518 is default in repo; lower = faster
CAM_INDEX = 0
SKIP_EVERY_N = 2          # 1 = no skip, 2 = run depth every other frame
WINDOW_TITLE = "RGB | Depth (Pillow/Tkinter)"
USE_TORCH_COMPILE = True
USE_CHANNELS_LAST = True
USE_FP16 = True           # CUDA only
SHOW_TEXT = True

assert torch.cuda.is_available(), "CUDA GPU not available."

# =========================================================
# PyTorch speed knobs
# =========================================================
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

# =========================================================
# Load model
# =========================================================
model = DepthAnythingV2(
    encoder=ENCODER,
    features=128,
    out_channels=[96, 192, 384, 768]
)

state_dict = torch.load(
    f"checkpoints/depth_anything_v2_{ENCODER}.pth",
    map_location="cpu"
)
model.load_state_dict(state_dict)
model = model.to(DEVICE).eval()

if USE_CHANNELS_LAST:
    model = model.to(memory_format=torch.channels_last)

if USE_TORCH_COMPILE and hasattr(torch, "compile"):
    # mode="reduce-overhead" is often a good fit for inference loops
    model = torch.compile(model, mode="reduce-overhead")

print(f"Loaded model: {ENCODER}")
print("Running inference on GPU")

# =========================================================
# Helper: GPU-friendly inference
# Keeps post-processing on GPU instead of using infer_image()
# =========================================================
@torch.no_grad()
def infer_depth_gpu(raw_bgr_frame: np.ndarray, input_size: int):
    # Official helper does CPU preprocess + tensor upload
    image, (h, w) = model.image2tensor(raw_bgr_frame, input_size)

    if USE_CHANNELS_LAST:
        image = image.contiguous(memory_format=torch.channels_last)

    # Mixed precision on CUDA
    if USE_FP16:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            depth = model.forward(image)
            depth = F.interpolate(
                depth[:, None],
                size=(h, w),
                mode="bilinear",
                align_corners=True
            )[0, 0]
    else:
        depth = model.forward(image)
        depth = F.interpolate(
            depth[:, None],
            size=(h, w),
            mode="bilinear",
            align_corners=True
        )[0, 0]

    # Normalize on GPU
    depth = depth - depth.min()
    depth = depth / (depth.max() + 1e-8)

    # Convert only once at the end for display
    depth_u8 = (depth * 255.0).clamp(0, 255).to(torch.uint8)

    return depth_u8

# =========================================================
# Tkinter + Pillow UI
# =========================================================
root = tk.Tk()
root.title(WINDOW_TITLE)

label = tk.Label(root)
label.pack()

running = True
last_depth_rgb = None
frame_id = 0
last_infer_ms = 0.0
last_fps = 0.0

def on_close():
    global running
    running = False
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)

# =========================================================
# Camera
# =========================================================
cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

def update_frame():
    global running, frame_id, last_depth_rgb, last_infer_ms, last_fps

    if not running:
        return

    ret, frame_bgr = cap.read()
    if not ret:
        root.after(1, update_frame)
        return

    frame_id += 1

    # Compute depth only on selected frames
    run_depth = (frame_id % SKIP_EVERY_N == 1) or (last_depth_rgb is None)

    if run_depth:
        start = time.time()

        depth_u8 = infer_depth_gpu(frame_bgr, INPUT_SIZE)

        # Back to CPU only for visualization
        depth_u8 = depth_u8.cpu().numpy()

        # Use OpenCV colormap or replace with your own LUT if you want
        # This is only for display, not model inference
        depth_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
        depth_rgb = cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)

        last_depth_rgb = depth_rgb

        last_infer_ms = (time.time() - start) * 1000.0
        last_fps = 1000.0 / last_infer_ms if last_infer_ms > 0 else 0.0

        print(f"Inference: {last_infer_ms:.1f} ms")
    else:
        depth_rgb = last_depth_rgb

    # Prepare RGB frame for display
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Side-by-side image
    combined = np.hstack([frame_rgb, depth_rgb])

    # Pillow image
    pil_img = Image.fromarray(combined)

    # Draw text with Pillow instead of cv2.putText
    if SHOW_TEXT:
        draw = ImageDraw.Draw(pil_img)
        text = f"{last_infer_ms:.1f} ms | {last_fps:.1f} FPS | {ENCODER} | input={INPUT_SIZE}"
        draw.rectangle((10, 10, 520, 48), fill=(0, 0, 0))
        draw.text((20, 18), text, fill=(255, 255, 255))

    tk_img = ImageTk.PhotoImage(image=pil_img)
    label.imgtk = tk_img
    label.configure(image=tk_img)

    root.after(1, update_frame)

try:
    update_frame()
    root.mainloop()
finally:
    running = False
    cap.release()

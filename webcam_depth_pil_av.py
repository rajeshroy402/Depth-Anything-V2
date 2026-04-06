import av
import torch
import numpy as np
import matplotlib
from PIL import Image, ImageTk
import tkinter as tk

from depth_anything_v2.dpt import DepthAnythingV2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model_configs = {
    "vitb": {
        "encoder": "vitb",
        "features": 128,
        "out_channels": [96, 192, 384, 768]
    }
}

model = DepthAnythingV2(**model_configs["vitb"])
model.load_state_dict(
    torch.load(
        "checkpoints/depth_anything_v2_vitb.pth",
        map_location="cpu",
        weights_only=True
    )
)
model = model.to(DEVICE).eval()

container = av.open("/dev/video0", format="v4l2")
stream = container.streams.video[0]

cmap = matplotlib.colormaps.get_cmap("Spectral_r")

root = tk.Tk()
root.title("Depth Anything Webcam")
label = tk.Label(root)
label.pack()

frame_iter = container.decode(video=0)

def update_frame():
    try:
        frame = next(frame_iter)
    except StopIteration:
        root.after(10, update_frame)
        return

    img = frame.to_ndarray(format="rgb24")

    depth = model.infer_image(img, 518)

    depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
    depth = depth.astype(np.uint8)

    depth_vis = (cmap(depth)[:, :, :3] * 255).astype(np.uint8)

    left = Image.fromarray(img)
    right = Image.fromarray(depth_vis)

    tile = Image.new("RGB", (left.width + right.width, left.height))
    tile.paste(left, (0, 0))
    tile.paste(right, (left.width, 0))

    tile = tile.resize((1280, 480))

    imgtk = ImageTk.PhotoImage(tile)
    label.imgtk = imgtk
    label.configure(image=imgtk)

    root.after(1, update_frame)

def on_close():
    container.close()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)

update_frame()
root.mainloop()

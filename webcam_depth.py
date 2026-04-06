import cv2
import matplotlib
import numpy as np
import torch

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
        map_location="cpu"
    )
)
model = model.to(DEVICE).eval()

cap = cv2.VideoCapture(0)  # laptop webcam
cmap = matplotlib.colormaps.get_cmap("Spectral_r")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    depth = model.infer_image(frame, 518)

    depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
    depth = depth.astype(np.uint8)

    depth_vis = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)

    combined = np.hstack((frame, depth_vis))

    cv2.imshow("Webcam Depth", combined)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

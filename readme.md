# Multi-Object Depth Comparison

This repository runs **object detection + monocular depth estimation** on a live video source and compares configured object groups in real time.

The system supports:
- **Detector model** as either `.pt` or `.engine`
- **Depth model** as either `.pth/.pt` or `.engine`
- **Segmentation or plain detection** workflows
- **Multiple object groups** through a JSON mapping file
- **Live video overlay**
- **Live-refreshing terminal table**

The main entrypoint is:

```bash
python deep-detect-fixed-dist-understanding-with-engine-multi.py
```

---

## What this project does

For every frame from the selected source, the pipeline:

1. Reads the frame from a webcam, USB camera, video file, or stream.
2. Runs the detector to find the configured classes.
3. Runs the depth model to generate a depth map for the frame.
4. Extracts a robust depth estimate for each detected object.
5. Pairs configured objects together using the mapping file.
6. Compares their depths and determines whether a target object is:
   - **behind**
   - **in front**
   - **at similar depth**
7. Displays the result:
   - on the video feed
   - in a live-refreshing terminal table

---

## Repository structure

Typical files used by this workflow:

```text
.
├── deep-detect-fixed-dist-understanding-with-engine-multi.py
├── comparisons.json
├── checkpoints/
│   └── depth_anything_v2_vitb.pth
└── README.md
```

---

## Model support

### Detector
The detector can be:
- a **PyTorch model** (`.pt`)
- a **TensorRT engine** (`.engine`)

Examples:
- `yolov8m-seg.pt`
- `yolov8s-seg.engine`
- `yolov8m.pt`

### Depth model
The depth model can be:
- a **PyTorch checkpoint** (`.pth` / `.pt`)
- a **TensorRT engine** (`.engine`)

Examples:
- `checkpoints/depth_anything_v2_vitb.pth`
- `depth_anything_v2_vitb.engine`

When using a PyTorch depth checkpoint, you must also pass the matching encoder through `--depth-encoder`.

---

## Installation

Create and activate your Python environment first.

Example:

```bash
python -m venv vision
source vision/bin/activate
```

Install dependencies:

```bash
pip install torch torchvision torchaudio
pip install ultralytics opencv-python pillow numpy
```

If you want to use TensorRT depth engines, ensure TensorRT is installed in your environment.

---

## Required files

### Depth checkpoint example
If you are using the `vitb` PyTorch depth model:

```text
checkpoints/depth_anything_v2_vitb.pth
```

### Mapping file example
Create `comparisons.json` like this:

```json
{
  "groups": [
    {
      "name": "human_group",
      "classes": ["person", "bottle", "chair"]
    },
    {
      "name": "road_group",
      "classes": ["truck", "cap", "bicycle"]
    }
  ]
}
```

### How mapping works
Each group works like this:
- the **first class** is treated as the **anchor class**
- each anchor instance is paired with the nearest unmatched instance from the remaining classes

Example:

```json
{
  "name": "human_group",
  "classes": ["person", "bottle", "chair"]
}
```

This means:
- `person#1` will be compared with the nearest `bottle` and nearest `chair`
- `person#2` will be compared with the next nearest unmatched `bottle` and `chair`

---

## Usage

### Your primary command

```bash
python deep-detect-fixed-dist-understanding-with-engine-multi.py \
  --source 2 \
  --detector-model yolov8m-seg.pt \
  --depth-model checkpoints/depth_anything_v2_vitb.pth \
  --depth-encoder vitb \
  --mapping-file comparisons.json \
  --depth-order higher-closer \
  --fp16 --channels-last
```

### What this command means
- `--source 2`  
  Uses camera index `2`

- `--detector-model yolov8m-seg.pt`  
  Uses YOLOv8 medium segmentation model for detection

- `--depth-model checkpoints/depth_anything_v2_vitb.pth`  
  Uses the Depth Anything V2 base checkpoint

- `--depth-encoder vitb`  
  Tells the script which encoder architecture to use for the `.pth` checkpoint

- `--mapping-file comparisons.json`  
  Loads comparison groups from JSON

- `--depth-order higher-closer`  
  Interprets larger depth values as closer to the camera

- `--fp16`  
  Enables mixed precision where supported

- `--channels-last`  
  Enables channels-last memory format for PyTorch depth inference

---

## Source options

The `--source` argument supports:
- camera index like `0`, `1`, `2`
- video file path
- RTSP stream URL

Examples:

### Laptop webcam
```bash
--source 0
```

### USB webcam
```bash
--source 1
```

### Another USB camera
```bash
--source 2
```

### Video file
```bash
--source demo.mp4
```

### RTSP stream
```bash
--source rtsp://user:pass@ip:554/stream
```

---

## CLI arguments

### Core
- `--source`
- `--detector-model`
- `--depth-model`
- `--depth-encoder`
- `--mapping-file`

### Detector tuning
- `--yolo-imgsz`
- `--yolo-conf`

### Depth behavior
- `--depth-order`  
  Choices:
  - `higher-closer`
  - `higher-farther`

- `--depth-margin`  
  Minimum gap before declaring in-front / behind

- `--depth-input-size`

### Stability
- `--smooth-window`
- `--frame-skip`

### Performance
- `--fp16`
- `--channels-last`
- `--torch-compile`

---

## Output behavior

### On video
The application overlays:
- object labels like `person#1`, `bottle#1`
- pair links between compared objects
- compact status lines at the top of the frame

### In terminal
The script shows a **live-refreshing table** instead of continuously appending logs.

The table contains:
- group / anchor object
- target object
- relation
- depth gap
- anchor depth
- target depth

---

## Segmentation vs detection

### Segmentation model
If the detector provides masks, the script uses the mask region to estimate object depth more robustly.

Examples:
- `yolov8m-seg.pt`
- `yolov8s-seg.engine`

### Plain detection model
If the detector provides only bounding boxes, the script falls back to a focused box-based depth region.

Examples:
- `yolov8m.pt`
- `yolov8s.engine`

---

## Multi-object handling

If multiple instances of the same class are detected, the script labels them from left to right:
- `person#1`
- `person#2`
- `bottle#1`
- `bottle#2`

These labels are used consistently inside the current frame for pairing and comparison.

---

## Depth interpretation

This system is primarily for **relative depth comparison**.

It is useful for:
- behind / in front decisions
- comparing spatial ordering
- scene understanding

It should not be treated as a guaranteed physically calibrated distance measurement unless you explicitly use a calibrated metric-depth workflow.

---

## Performance notes

For better speed:
- use TensorRT `.engine` models where available
- use `--fp16`
- use `--channels-last` for PyTorch depth mode
- increase `--frame-skip` if needed
- reduce `--depth-input-size` if latency matters more than detail

---

## Troubleshooting

### Camera source not opening
Try another source index:

```bash
--source 0
--source 1
--source 2
```

### Wrong front/behind interpretation
Switch:

```bash
--depth-order higher-farther
```

or:

```bash
--depth-order higher-closer
```

depending on how your depth model behaves in practice.

### Too much flickering
Increase:

```bash
--smooth-window 9
```

and/or increase:

```bash
--depth-margin 0.07
```

### Need better detection quality
Use a stronger model, for example:

```bash
yolov8m-seg.pt
```

instead of smaller variants.

---

## Example commands

### PyTorch detector + PyTorch depth

```bash
python deep-detect-fixed-dist-understanding-with-engine-multi.py \
  --source 2 \
  --detector-model yolov8m-seg.pt \
  --depth-model checkpoints/depth_anything_v2_vitb.pth \
  --depth-encoder vitb \
  --mapping-file comparisons.json \
  --depth-order higher-closer \
  --fp16 --channels-last
```

### TensorRT detector + TensorRT depth

```bash
python deep-detect-fixed-dist-understanding-with-engine-multi.py \
  --source 1 \
  --detector-model yolov8s-seg.engine \
  --depth-model depth_anything_v2_vitb.engine \
  --mapping-file comparisons.json \
  --depth-order higher-closer \
  --fp16
```

### RTSP source example

```bash
python deep-detect-fixed-dist-understanding-with-engine-multi.py \
  --source rtsp://user:pass@ip:554/stream \
  --detector-model yolov8m-seg.pt \
  --depth-model checkpoints/depth_anything_v2_vitb.pth \
  --depth-encoder vitb \
  --mapping-file comparisons.json \
  --depth-order higher-closer \
  --fp16 --channels-last
```

---

## Summary

This repository is a configurable real-time spatial comparison system that combines:
- object detection / segmentation
- monocular depth estimation
- mapping-based object pairing
- live video visualization
- live terminal comparison table

It is designed to answer questions like:
- Is the bottle behind the person?
- Which chair is nearest to which person?
- Is the bicycle behind the truck?
- Which configured objects should be compared in each group?

---

## Quick start

If you only want to run the main tested command, use this:

```bash
python deep-detect-fixed-dist-understanding-with-engine-multi.py \
  --source 2 \
  --detector-model yolov8m-seg.pt \
  --depth-model checkpoints/depth_anything_v2_vitb.pth \
  --depth-encoder vitb \
  --mapping-file comparisons.json \
  --depth-order higher-closer \
  --fp16 --channels-last
```


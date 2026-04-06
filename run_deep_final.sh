#!/bin/bash
python deep-detect-fixed-dist-understanding-with-engine-multi.py   --source 2   --detector-model yolov8m-seg.pt   --depth-model checkpoints/depth_anything_v2_vitb.pth   --depth-encoder vitb   --mapping-file comparisons.json   --depth-order higher-closer   --fp16 --channels-last

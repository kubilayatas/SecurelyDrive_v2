#!/bin/bash
# Clean up GStreamer cache
rm ~/.cache/gstreamer-1.0/registry.aarch64.bin

# Set library preloads
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libGLdispatch.so.0
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/gstreamer-1.0/libgstnvvidconv.so
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/gstreamer-1.0/libgstnvcompositor.so
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/tegra/libnvbuf_utils.so

source ~/.bashrc

# Run the detection script using relative path
# Assuming this script is run from the project root
python3 new_detect.py --img 416 --conf 0.4 --drv-gaze --source csicam --lstm-detect --LSTMWeights weights/regress.pkl --deviceGAZE 0

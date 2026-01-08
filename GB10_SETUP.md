# Running YOLO-World on NVIDIA GB10 (Blackwell)

This guide documents how to set up and run the YOLO-World demo on an NVIDIA GB10 system.

## System Information

| Component | Version |
|-----------|---------|
| GPU | NVIDIA GB10 (Blackwell, compute 12.1) |
| OS | Ubuntu 24.04.3 LTS (aarch64) |
| System CUDA | 13.0 |
| Python | 3.12.3 |

---

## Problem: mmcv CUDA Compilation Fails

The original YOLO-World demo uses the OpenMMLab ecosystem (mmcv, mmdet, mmyolo), which requires compiling CUDA extensions.

### Error Encountered

```
RuntimeError: ('The detected CUDA version (%s) mismatches the version that was used to compile
PyTorch (%s). Please make sure to use the same CUDA versions.', '13.0', '12.8')
```

**Root Cause**: 
- System CUDA: 13.0
- PyTorch nightly (with Blackwell sm_121 support): compiled with CUDA 12.8
- mmcv attempts to compile CUDA extensions using system nvcc (13.0), which conflicts

Pre-built mmcv wheels don't include sm_121 (Blackwell) architecture, so compilation from source is required—but fails due to the version mismatch.

---

## Solution: Use Ultralytics YOLO-World

The [ultralytics](https://github.com/ultralytics/ultralytics) package provides YOLO-World **without mmcv dependency**.

### Step-by-Step Setup

```bash
# 1. Clone the repository
cd /home/charles-chang
git clone https://github.com/AILab-CVC/YOLO-World.git yoloworld
cd yoloworld

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Upgrade pip
pip install --upgrade pip wheel setuptools

# 4. Install PyTorch with Blackwell support (nightly with CUDA 12.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

# 5. Verify CUDA is working
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
# Expected output: CUDA: True, GPU: NVIDIA GB10

# 6. Install ultralytics (includes YOLO-World)
pip install ultralytics gradio

# 7. Run the demo
python demo/yoloworld_demo.py
```

### Demo Script

Created a new demo at `demo/yoloworld_demo.py` using ultralytics:

```python
from ultralytics import YOLO
import torch

model = YOLO("yolov8l-worldv2.pt")

# IMPORTANT: Set classes on CPU to avoid CLIP tokenizer CUDA issue
model.to("cpu")
model.set_classes(["person", "car", "dog", "cat"])

# Then run inference on GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
results = model.predict(source="image.jpg", device=device)
```

---

## Access the Demo

| Access | URL |
|--------|-----|
| Local | http://localhost:8070 |
| LAN | http://192.168.145.70:8070 |

The server binds to `0.0.0.0:8070`, making it accessible from other devices on the network.

---

## Problem 2: CLIP Tokenizer CUDA Device Mismatch

When running `model.set_classes()` on CUDA, you may encounter:

```
RuntimeError: Expected all tensors to be on the same device, but got index is on cpu, 
different from other tensors on cuda:0 (when checking argument in method wrapper_CUDA__index_select)
```

**Root Cause**: The CLIP text encoder's token embedding expects tensors on CPU, but the model is on CUDA.

**Solution**: Call `set_classes()` while the model is on CPU, then move to CUDA for inference:

```python
model.to("cpu")
model.set_classes(classes)  # CLIP tokenization happens on CPU
# Inference uses device="cuda" parameter
results = model.predict(source=image, device="cuda")
```

---

## Key Takeaways

1. **GB10 requires PyTorch nightly** for sm_121 (Blackwell) CUDA support
2. **Pre-built mmcv wheels** don't support Blackwell, and source compilation fails due to CUDA mismatch
3. **Use ultralytics** as an alternative—provides YOLO-World with pure PyTorch, no mmcv needed
4. **PyTorch nightly cu128** works on GB10 despite system CUDA being 13.0 (driver compatibility)
5. **CLIP tokenizer bug**: Call `set_classes()` on CPU to avoid device mismatch

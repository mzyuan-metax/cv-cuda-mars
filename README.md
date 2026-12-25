# CV-CUDA

[中文版](README_CN.md)

[//]: # "SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
[//]: # "SPDX-License-Identifier: Apache-2.0"

Mars HTHPCC port of CV-CUDA — a GPU-accelerated computer vision / image
processing operator library.

## 1. Overview

CV-CUDA is an open-source project for building efficient, cloud-scale AI
imaging and computer vision applications: GPU-accelerated image
pre-/post-processing pipelines (55 operator classes — resize, color
conversion, filtering, morphology, geometric transforms, feature detection,
etc.), with a C API and Python bindings (`cvcuda` + `nvcv` modules,
interoperable data plane via DLPack / `__cuda_array_interface__`). The
upstream project is a collaboration between NVIDIA and ByteDance.

- Upstream repository: [https://github.com/CVCUDA/CV-CUDA](https://github.com/CVCUDA/CV-CUDA) (tag `v0.7.0-beta`)
- License: Apache-2.0 (see [LICENSE.md](LICENSE.md))
- This repository is the upstream source ported to the Mars HTHPCC stack:
  CUDA kernels compile to Mars GPU through the cu-bridge toolchain
  (nvcc→cucc→htcc); runtime APIs map through the stack's compatibility layer.
  Upstream README backup: [mars/README.orig.md](mars/README.orig.md).

### Versions

| Upstream version | Branch | Status | Highlights |
|---|---|---|---|
| 0.7.0-beta | `main` + `0.7.0-beta` | released (tag `v0.7.0-beta` + wheel) | 53 Python operator surface fully built; cu-bridge pure-CUDA CMake build; Python 3.12 wheel; upstream suite 469/472 |

## 2. Features

**Supported** (53 Python operator surface fully built; verification in §3 and
[AGENTS.md](AGENTS.md) §6):

- Geometry/resampling: resize (linear/nearest/lanczos/...), pillow resize, HQ
  resize, rotate, warp affine/perspective, remap, center crop, custom crop,
  random resized crop, flip, copy-make-border
- Color/type: cvtcolor (multi color-space conversion), adv cvtcolor, color
  twist, brightness/contrast, gamma contrast, convert to, reformat, channel
  reorder, composite, erase, stack, pad & stack, normalize
- Filtering: gaussian, box blur, average blur, median blur, bilateral, joint
  bilateral, laplacian, inpaint, adaptive threshold, threshold (incl. OTSU)
- Morphology/histogram: morphology (erode/dilate/open/close/...), histogram,
  histogram equalization
- Analysis/features: label (connected components), min/max loc, NMS, SIFT,
  find homography, pairwise matcher, min area rect, bnd box, OSD (box/line/
  circle/text overlay), conv2d
- Data types: U8/U16/S8/S16/S32/F16/F32/F64 tensors and image format families
  (incl. NV12/YUYV color formats)
- Quantization surface: image domain centers on U8/U16/F32; INT8/FP16/BF16
  within hardware spec, INT4 usable; FP8/FP4 not hardware-supported

**Not supported / boundaries**:

- FP8/FP4 quantization paths (not hardware-supported)
- Windows/WSL2/aarch64 platforms (this port is Linux x86_64 only)
- Upstream C++ test suite and benchmarks (build disabled; verification uses
  the upstream Python suite, see AGENTS.md)
- Known defects (tracked): pairwise matcher float32 feature input (KI-CVCUDA-01,
  uint8 features fully functional); rotate non-zero-angle content under
  verification (KI-CVCUDA-02)

## 3. Functionality

Core capabilities: GPU image pre-/post-processing pipelines for cloud-scale
AI imaging (resize/color/blur/morphology/feature ops), DLPack/`__cuda_array_interface__`
data-plane interop with PyTorch/NumPy, C API + Python bindings.

Test coverage (categories involved in this project):

- **Operators**: 53/53 supported (100%) — upstream Python suite (472 cases,
  469 passed; 3 whitelisted: 2 known match-float32 defects + 1 vendor-reference
  self-failure parity) + 16 independent numpy-reference numeric groups +
  on-device edge probes. Lists: [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)
- **Function API**: 325/325 public APIs (cvcuda 233 incl. 53 `*_into` +
  nvcv 92), exactly matching the vendor reference package (100%).
  List: [mars/reports/api-coverage.md](mars/reports/api-coverage.md)

Reproducible runner: `bash mars/tests/run_all.sh` (six steps; details in
[mars/tests/README.md](mars/tests/README.md)).

## 4. Prompt

```text
You are the cv-cuda-mars maintenance agent (CV-CUDA 0.7.0-beta -> Mars HTHPCC).
Session gate: load mars-hpcc-github + mars-hpcc-offline-build + mars-hpcc-audit
+ mars-hpcc-cv-cuda skills first; read their "pending verification / known gaps"
sections. Real machine: ssh short commands, nohup+detach long GPU jobs, poll;
pick a free GPU (ht-smi) under flock; HPCC_PATH before import torch; never
pkill -f. Build: ninja in PATH, taskset -c 0-7 nice -n 10, cu-bridge heavy.
Test: bash mars/tests/run_all.sh (API surface 233/92/53; suite whitelist;
warp 32-lane regression). Red lines: no vendor ids / GPU model numbers /
SDK versions in README; audit.sh before push; Conventional commits (no version
numbers); Gitee mirror; Projects writeback.
```

Full version and constraints: [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

Prerequisites: Mars HTHPCC SDK (with cu-bridge), gcc ≥ 9.4, cmake ≥ 3.20,
ninja, patchelf, Python 3.12.

```bash
# environment variables and private toolkit root: see mars/QUICK_START.md §1
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON=ON \
  -DPython_EXECUTABLE=$HOME/venv-cvcuda/bin/python \
  -DCMAKE_MODULE_PATH=$HPCC_PATH/tools/cu-bridge/cmake_module/hpcc \
  -DCUDA_TOOLKIT_ROOT_DIR=$HOME/cvcuda-cudir \
  -DCMAKE_CUDA_FLAGS="-std=c++17" -DENABLE_LTO=OFF \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_SHARED_LINKER_FLAGS="-L$HPCC_PATH/lib -Wl,--no-as-needed -lruntime_cu"
  # full flags (SDK include group, etc.): mars/QUICK_START.md §1.4
cmake --build build -- -j 16
```

Wheel output: `build/python3.12/wheel/`. Full steps: [mars/QUICK_START.md](mars/QUICK_START.md).

## 6. Verification

```bash
pip install build/python3.12/wheel/cvcuda_cu11-0.7.0+cv.cuda0.7.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
export HPCC_PATH=$HPCC_PATH CUDA_VISIBLE_DEVICES=<free-gpu>
bash mars/tests/run_all.sh
```

Result summary (Mars GPU): upstream Python suite (59 files) **469 passed /
3 failed** (whitelist: 2 match-float32 known port defects + 1 vendor-reference
self-failure parity); API surface identical to vendor reference (cvcuda 233 /
nvcv 92); warp 32-lane semantics regression pass; vendor cross-check parity
pass. Details: [AGENTS.md](AGENTS.md) §6.

## 7. Run (Demo)

```python
import numpy as np, torch, cvcuda, nvcv

class CudaBuffer: pass
h = np.random.default_rng(0).integers(0, 256, (2, 32, 48, 3), dtype=np.uint8)
dev = torch.as_tensor(h, device="cuda")
buf = CudaBuffer()
buf.__cuda_array_interface__ = dev.__cuda_array_interface__
buf.obj = dev
t = nvcv.as_tensor(buf, layout="NHWC")

out = cvcuda.flip(t, 1)
r = cvcuda.resize(t, (2, 64, 96, 3), cvcuda.Interp.LINEAR)
g = cvcuda.cvtcolor(t, cvcuda.ColorConversion.BGR2GRAY)
result = torch.as_tensor(out.cuda()).cpu().numpy()
```

Demo cases: [mars/samples/README.md](mars/samples/README.md)
(image pipeline demo: resize → cvtcolor → threshold(OTSU) → histogram).
Operator usage: upstream [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) and
`tests/cvcuda/python/test_op*.py` (the upstream Python tests are the best
use-case library).

## 8. Requirements

- **Hardware**: Mars GPU
- **Software**: HTHPCC SDK ≥ 3.10.2; Linux x86_64; gcc ≥ 9.4; cmake ≥ 3.20;
  ninja; patchelf; Python 3.12 (cp312 only)
- **Key dependencies** (test/verification surface; library runtime deps: none):

| Dependency | Version | Note |
|---|---|---|
| numpy | 1.26.4 | test data plane |
| torch | 2.13.1 | test-only CUDA bridge (not a runtime dep) |
| pytest | 9.2.0 | upstream suite runner |

Dependency file: [mars/requirements.txt](mars/requirements.txt); installer:
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh) (offline-aware).

## 9. Release

- Tag: `v0.7.0-beta` (same name as upstream)
- Prebuilt wheel: `cvcuda_cu11-0.7.0+cv.cuda0.7.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
  (Releases page attachment; Python 3.12 / Linux x86_64 / Mars GPU)
- Releases: [https://github.com/mzyuan-metax/cv-cuda-mars/releases](https://github.com/mzyuan-metax/cv-cuda-mars/releases)
- License & citation: Apache-2.0 ([LICENSE.md](LICENSE.md)); upstream
  bibtex in its README

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
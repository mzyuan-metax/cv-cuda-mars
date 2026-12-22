# CV-CUDA

[//]: # "SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
[//]: # "SPDX-License-Identifier: Apache-2.0"

CV-CUDA 的 Mars HTHPCC 移植版——GPU 加速的计算机视觉/图像处理算子库。

**版本线**：`cv-cuda0.7.0-hpcc3.10.2.6`（分支 `v0.7.0-beta`，与上游 tag 同名）。

## 1. 概述

CV-CUDA 是一个开源项目，用于构建高效的云端规模 AI 成像与计算机视觉应用：以 GPU 加速
图像前/后处理管线（缩放、色彩转换、滤波、形态学、几何变换、特征检测等 55 类算子），
提供 C API 与 Python 绑定（`cvcuda` + `nvcv` 模块，支持 DLPack/`__cuda_array_interface__`
数据面互通）。上游起源为 NVIDIA 与 ByteDance 的协作项目。

- 上游仓库：[https://github.com/CVCUDA/CV-CUDA](https://github.com/CVCUDA/CV-CUDA)（tag `v0.7.0-beta`）
- 许可证：Apache-2.0（见 [LICENSE.md](LICENSE.md)）
- 本仓库为上游源码在 Mars HTHPCC 栈上的移植：CUDA 内核经 cu-bridge 编译链
  （nvcc→cucc→htcc）编译至 Mars GPU，运行时 API 经栈内兼容层映射。

## 2. 特性

**支持**（55 算子全量构建，真卡验证见 §4 与 AGENTS.md §6）：

- 几何/重采样：resize（linear/nearest/lanczos 等）、pillow resize、HQ resize、rotate、
  warp affine/perspective、remap、center crop、custom crop、random resized crop、flip
- 色彩/类型：cvtColor（多色彩空间互转）、advCvtColor、color twist、brightness/contrast、
  gamma contrast、convert to、reformat、channel reorder、composite、erase、stack、pad & stack
- 滤波：gaussian、box blur、average blur、median blur、bilateral、joint bilateral、
  laplacian、inpaint、adaptive threshold、threshold（含 OTSU）
- 形态学/直方图：morphology（erode/dilate/open/close 等）、histogram、histogram equalization
- 分析/特征：label（连通域）、min/max loc、NMS、SIFT、find homography、pairwise matcher、
  min area rect、bnd box、OSD（框/线/圆/文本叠加）
- 数据类型：U8/U16/S8/S16/S32/F16/F32/F64 张量与图像格式族（含 NV12/YUYV 等色彩格式）
- 量化面：图像处理域以 U8/U16/F32 为主；INT8/FP16/BF16 在硬件规格内，INT4 可用；
  FP8/FP4 非本硬件支持项

**不支持/边界**：

- FP8/FP4 量化路径（非硬件支持）
- Windows/WSL2/aarch64 平台（本移植仅 Linux x86_64）
- 上游 C++ 测试套件与基准（构建未启用；验证走上游 Python 套件，见 AGENTS.md）

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` / `v0.7.0-beta` | 0.7.0-beta | 55 算子全量，cu-bridge 构建链，Python 3.12 wheel |

## 3. 编译

前置：Mars HTHPCC SDK（含 cu-bridge）、gcc ≥ 9.4、cmake ≥ 3.20、ninja、patchelf、Python 3.12。

```bash
# 环境变量与私有 toolkit root 构造见 AGENTS.md §4.2/§4.3
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON=ON \
  -DCMAKE_MODULE_PATH=$HPCC_PATH/tools/cu-bridge/cmake_module/hpcc \
  -DCUDA_TOOLKIT_ROOT_DIR=$HOME/cvcuda-cudir \
  -DCMAKE_CUDA_FLAGS="-std=c++17" -DENABLE_LTO=OFF \
  ...（完整 flags 见 AGENTS.md §4.4）
cmake --build build -- -j 16
```

产物 wheel：`build/python3.12/wheel/cvcuda_cu11-0.7.0+cv.cuda0.7.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
（本地版本段经 setuptools 规范化；以 pip install 实测为准）。完整构建说明（含全部
环境变量、SDK include 目录组、链接标志、已知坑）见 [AGENTS.md](AGENTS.md)。

## 4. 验证

测试条件：Mars GPU、HPCC SDK 3.10.2.6、Python 3.12 隔离 venv、numpy + torch
（数据面桥接，仅测试用）。

```bash
pip install cvcuda_cu11-0.7.0+cv.cuda0.7.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
# 上游 Python 测试套件（59 文件，随厂商参考包提供）
python -m pytest <suite>/cvcuda -q
```

双轨验证（真卡数据见 [AGENTS.md](AGENTS.md) §6）：

1. **vs 上游/厂商参考**：同一确定性输入下，移植 wheel 与厂商参考 wheel 的算子输出契约级对比
   （SDK 代不同，非位级 oracle）；
2. **vs CPU 参考**：代表性算子与 numpy/CPU 参考实现的数值对拍。

结果摘要（Mars GPU，SDK 3.10.2.6）：上游 Python 测试套件（59 文件）移植 wheel
**469 passed / 3 failed**（厂商参考基线 471/1：minarearect 一例为厂商参考自身失败，parity；
match float32 两例为已知移植缺陷，见 AGENTS.md §6/§7）；API 面与厂商参考完全一致
（cvcuda 233 / nvcv 92）；flip/threshold 等算子数值精确对拍通过。

## 5. 运行

```python
import numpy as np
import torch
import cvcuda

# 数据面：numpy -> CUDA buffer（__cuda_array_interface__）-> nvcv.Tensor
class CudaBuffer: pass
h = np.random.default_rng(0).integers(0, 256, (2, 32, 48, 3), dtype=np.uint8)
dev = torch.as_tensor(h, device="cuda")
buf = CudaBuffer()
buf.__cuda_array_interface__ = dev.__cuda_array_interface__
buf.obj = dev
t = cvcuda.as_tensor(buf, layout="NHWC")

out = cvcuda.flip(t, 1)                      # 水平翻转
r = cvcuda.resize(t, (2, 64, 96, 3), cvcuda.Interp.LINEAR)
g = cvcuda.cvtcolor(t, cvcuda.ColorConversion.BGR2GRAY)
result = torch.as_tensor(out.cuda()).cpu().numpy()
```

算子清单与用法详见上游 [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) 与各 `test_op*.py`
（上游 Python 测试即最佳用例库）。

## 6. Release 情况

- tag：`v0.7.0-beta`（与上游同名）
- 预编译 wheel：`cvcuda_cu11-0.7.0+cv.cuda0.7.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
  （Releases 页附件；Python 3.12 / Linux x86_64 / Mars GPU）
- 许可与引用：Apache-2.0（[LICENSE.md](LICENSE.md)）；上游项目引用见其 README bibtex 段

## 7. 免责声明 / Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.

# CV-CUDA

[English](README.md)

[//]: # "SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
[//]: # "SPDX-License-Identifier: Apache-2.0"

CV-CUDA 的 Mars HTHPCC 移植版——GPU 加速的计算机视觉/图像处理算子库。

## 1. 概述

CV-CUDA 是一个开源项目，用于构建高效的云端规模 AI 成像与计算机视觉应用：以 GPU 加速
图像前/后处理管线（缩放、色彩转换、滤波、形态学、几何变换、特征检测等 55 类算子），
提供 C API 与 Python 绑定（`cvcuda` + `nvcv` 模块，支持 DLPack/`__cuda_array_interface__`
数据面互通）。上游起源为 NVIDIA 与 ByteDance 的协作项目。

- 上游仓库：[https://github.com/CVCUDA/CV-CUDA](https://github.com/CVCUDA/CV-CUDA)（tag `v0.7.0-beta`）
- 许可证：Apache-2.0（见 [LICENSE.md](LICENSE.md)）
- 本仓库为上游源码在 Mars HTHPCC 栈上的移植：CUDA 内核经 cu-bridge 编译链
  （nvcc→cucc→htcc）编译至 Mars GPU，运行时 API 经栈内兼容层映射。
  上游 README 备份：[mars/README.orig.md](mars/README.orig.md)。

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 0.7.0-beta | `main` + `0.7.0-beta` | 已发布（tag `v0.7.0-beta` + wheel） | 53 Python 算子面全量构建；cu-bridge 纯 CUDA cmake 构建；Python 3.12 wheel；上游套件 469/472 |

## 2. 特性

**支持**（53 Python 算子面全量构建；验证见 §3 与 [AGENTS.md](AGENTS.md) §6）：

- 几何/重采样：resize（linear/nearest/lanczos 等）、pillow resize、HQ resize、rotate、
  warp affine/perspective、remap、center crop、custom crop、random resized crop、flip、
  copy-make-border
- 色彩/类型：cvtColor（多色彩空间互转）、adv cvtcolor、color twist、brightness/contrast、
  gamma contrast、convert to、reformat、channel reorder、composite、erase、stack、
  pad & stack、normalize
- 滤波：gaussian、box blur、average blur、median blur、bilateral、joint bilateral、
  laplacian、inpaint、adaptive threshold、threshold（含 OTSU）
- 形态学/直方图：morphology（erode/dilate/open/close 等）、histogram、histogram equalization
- 分析/特征：label（连通域）、min/max loc、NMS、SIFT、find homography、pairwise matcher、
  min area rect、bnd box、OSD（框/线/圆/文本叠加）、conv2d
- 数据类型：U8/U16/S8/S16/S32/F16/F32/F64 张量与图像格式族（含 NV12/YUYV 等色彩格式）
- 量化面：图像处理域以 U8/U16/F32 为主；INT8/FP16/BF16 在硬件规格内，INT4 可用；
  FP8/FP4 非硬件支持

**不支持/边界**：

- FP8/FP4 量化路径（非硬件支持）
- Windows/WSL2/aarch64 平台（本移植仅 Linux x86_64）
- 上游 C++ 测试套件与基准（构建未启用；验证走上游 Python 套件，见 AGENTS.md）
- 已知缺陷（追踪中）：pairwise matcher float32 特征输入（KI-CVCUDA-01，
  uint8 特征全功能）；rotate 非零角度内容待核（KI-CVCUDA-02）

## 3. 功能

核心能力：云端规模 AI 成像的 GPU 图像前/后处理管线（resize/色彩/滤波/形态学/特征算子），
与 PyTorch/NumPy 经 DLPack/`__cuda_array_interface__` 数据面互通，C API + Python 绑定。

测试覆盖（本项目涉及类别）：

- **算子**：53/53 支持（100%）——上游 Python 套件（472 例 469 过；3 例白名单：
  2 例 match float32 已知移植缺陷 + 1 例厂商参考自身失败 parity）+ 16 组独立
  numpy 参考数值对拍 + 真机边缘探针。清单：[mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)
- **函数 API**：325/325 公开 API（cvcuda 233 含 53 个 `*_into` + nvcv 92），
  与厂商参考包完全一致（100%）。清单：[mars/reports/api-coverage.md](mars/reports/api-coverage.md)

可复现 runner：`bash mars/tests/run_all.sh`（六步；详见
[mars/tests/README.md](mars/tests/README.md)）。

## 4. 提示词

```text
你是 cv-cuda-mars 维护代理（CV-CUDA 0.7.0-beta → Mars HTHPCC）。
会话门禁：先加载 mars-hpcc-github + mars-hpcc-offline-build + mars-hpcc-audit
+ mars-hpcc-cv-cuda 技能；读其「待验证 / 已知缺口」节。真机：ssh 短命令、
GPU 长任务 nohup+detached+轮询；选空闲卡（ht-smi）flock 排队；HPCC_PATH 先于
import torch；禁 pkill -f。编译：ninja 在 PATH、taskset -c 0-7 nice -n 10、
cu-bridge 重负载。测试：bash mars/tests/run_all.sh（API 面 233/92/53；套件
白名单；warp 32-lane 回归）。红线：README 禁厂商标识/GPU 型号/SDK 版本号；
推送前 audit.sh；Conventional commits（无版本号）；Gitee 镜像；Projects 回写。
```

完整版与约束：[mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

前置：Mars HTHPCC SDK（含 cu-bridge）、gcc ≥ 9.4、cmake ≥ 3.20、ninja、patchelf、Python 3.12。

```bash
# 环境变量与私有 toolkit root：见 mars/QUICK_START.md §1
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON=ON \
  -DPython_EXECUTABLE=$HOME/venv-cvcuda/bin/python \
  -DCMAKE_MODULE_PATH=$HPCC_PATH/tools/cu-bridge/cmake_module/hpcc \
  -DCUDA_TOOLKIT_ROOT_DIR=$HOME/cvcuda-cudir \
  -DCMAKE_CUDA_FLAGS="-std=c++17" -DENABLE_LTO=OFF \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_SHARED_LINKER_FLAGS="-L$HPCC_PATH/lib -Wl,--no-as-needed -lruntime_cu"
  # 完整 flags（SDK include 目录组等）：mars/QUICK_START.md §1.4
cmake --build build -- -j 16
```

产物 wheel：`build/python3.12/wheel/`。完整步骤：[mars/QUICK_START.md](mars/QUICK_START.md)。

## 6. 验证

```bash
pip install build/python3.12/wheel/cvcuda_cu11-0.7.0+cv.cuda0.7.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
export HPCC_PATH=$HPCC_PATH CUDA_VISIBLE_DEVICES=<空闲卡>
bash mars/tests/run_all.sh
```

结果摘要（Mars GPU）：上游 Python 套件（59 文件）**469 passed / 3 failed**
（白名单：2 例 match float32 已知移植缺陷 + 1 例厂商参考自身失败 parity）；
API 面与厂商参考完全一致（cvcuda 233 / nvcv 92）；warp 32-lane 语义回归通过。
详见 [AGENTS.md](AGENTS.md) §6。

## 7. 运行（Demo）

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

Demo 案例：[mars/samples/README.md](mars/samples/README.md)（图像管线 demo：
resize → cvtcolor → threshold(OTSU) → histogram）。算子用法详见上游
[DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) 与各 `tests/cvcuda/python/test_op*.py`
（上游 Python 测试即最佳用例库）。

## 8. Requirements

- **硬件**：Mars GPU
- **软件**：HTHPCC SDK ≥ 3.10.2；Linux x86_64；gcc ≥ 9.4；cmake ≥ 3.20；
  ninja；patchelf；Python 3.12（仅 cp312）
- **关键依赖**（测试/验证面；库运行依赖：无）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| numpy | 1.26.4 | 测试数据面 |
| torch | 2.13.1 | 仅测试 CUDA 桥接（非运行依赖） |
| pytest | 9.2.0 | 上游套件运行 |

依赖文件：[mars/requirements.txt](mars/requirements.txt)；安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

- tag：`v0.7.0-beta`（与上游同名）
- 预编译 wheel：`cvcuda_cu11-0.7.0+cv.cuda0.7.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
  （Releases 页附件；Python 3.12 / Linux x86_64 / Mars GPU）
- Releases：[https://github.com/mzyuan-metax/cv-cuda-mars/releases](https://github.com/mzyuan-metax/cv-cuda-mars/releases)
- 许可与引用：Apache-2.0（[LICENSE.md](LICENSE.md)）；上游 bibtex 见其 README

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
# ENV — 真机环境快照

离线真卡机环境口径（无 IP/凭据）。编译复现时以本文件为准；约束与踩坑见根
[AGENTS.md](../AGENTS.md)。

## 硬件与驱动

| 项 | 值 |
|---|---|
| GPU | 2× Mars GPU（htcore1000 架构；`ht-smi` 报告 warpSize=64，shuffle 子组语义 32-lane 实证） |
| 显存 | 64 GB HBM/卡 |
| 内核态驱动 | 3.100.2 |
| BIOS | 1.38.5.0 |
| GPU 排队 | 共享机：`flock /home/test/.gpu-test.lock` + `CUDA_VISIBLE_DEVICES` 选空闲卡；测前 `ht-smi` Process 段确认无占用 |

## SDK 与工具链

| 项 | 值 |
|---|---|
| HTHPCC SDK | `/opt/hpcc`（HPCC 3.10.2.6） |
| cu-bridge | `/opt/hpcc/tools/cu-bridge`（bin/cmake_module/include/lib/tools；nvcc→cucc→htcc） |
| 兼容层 toolkit | `~/fa-cudir`（共享，含 nvcc/gnu 包装器与 include/lib64） |
| 私有 toolkit root | `~/cvcuda-cudir`（本项目专用；bin 复制 + include/lib64 符号链接 + 补 nvvm/libdevice，见 QUICK_START §1.3） |
| gcc | 11.4.0（Ubuntu 22.04） |
| cmake | 3.27.9（构建 venv 内，wheelhouse 安装） |
| ninja | 1.13.2（构建 venv 内；**必须在 PATH**——缺失会 distutils 回退丢 `--offload-arch` 类标志） |
| patchelf | 0.19.3（wheel 打包用，构建 venv 内） |
| Python | 3.12.16（cp312；上游 Requires-Python ==3.12.*） |

## venv 布局（真机既有）

| venv | 用途 | 关键包 |
|---|---|---|
| `~/venv-cvcuda` | 构建 venv（cmake 的 Python_EXECUTABLE） | cmake/ninja/patchelf + 构建依赖 |
| `~/venv-cvcuda-test` | 测试 venv（移植 wheel） | cvcuda-cu11 0.7.0（移植）+ numpy 1.26.4 + torch 2.13.1（数据面桥接）+ pytest |
| `~/venv-cvcuda-vendor` | 厂商参考 venv（交叉对拍 oracle） | cvcuda-cu11 0.7.0（厂商参考代）+ numpy + torch |

## wheelhouse（离线依赖）

`~/cvcuda-wheelhouse/`：cmake、ninja、patchelf、pytest、numpy、setuptools、wheel、
packaging、pluggy、iniconfig 等构建/测试依赖轮子。安装一律
`pip install --no-index --find-links ~/cvcuda-wheelhouse`。

## 环境变量（运行期最小集）

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export CUDA_VISIBLE_DEVICES=<空闲卡>
```

构建期完整 export 块见 [QUICK_START.md](QUICK_START.md) §1.2 与 AGENTS.md §4.2。
`HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200`（htcc 模板编译重负载防超时）。

## 源码与产物位置（真机）

| 路径 | 内容 |
|---|---|
| `~/cv-cuda-mars-src/` | 源码工作树（与仓库 HEAD 树一致） |
| `~/cv-cuda-mars-src/build/python3.12/wheel/` | wheel 产物 |
| `~/cvcuda-vendor-tests/` | 上游 Python 套件副本（与树内 `tests/cvcuda/python/` 逐字节一致） |
| `~/cvcuda-probe/` | 调试探针（warp/ matcher 定性用，非交付物） |

## SDK 兼容口径

以 hpcc SDK 3.10.2.6 校准（cu-bridge + htcc + hcsolver/hcrand 兼容面）。SDK 升级须
复验构建链、链接口径与真卡探针（AGENTS.md §7）。
# QUICK_START — cv-cuda-mars

详细编译/验证/运行步骤。根目录 README 对应三节只保留可复制代码块，细节以本文件为准。

环境快照见 [ENV.md](ENV.md)；约束与踩坑见根 [AGENTS.md](../AGENTS.md)。

## 1. 编译

### 1.1 前置

- Mars HTHPCC SDK（`/opt/hpcc`，含 cu-bridge `/opt/hpcc/tools/cu-bridge`）
- gcc ≥ 9.4（实测 11.4）、cmake ≥ 3.20（实测 3.27）、**ninja（必须在 PATH，缺失会
  distutils 回退丢编译标志）**、patchelf、Python 3.12
- 子模块 pybind11/dlpack 已物化于 `3rdparty/`（cuOSD 仅上游系统测试参考，库构建不使用）

### 1.2 环境变量

```bash
export CUDA_HOME=$HOME/cvcuda-cudir      # 私有 toolkit root（见 1.3）
export HPCC_PATH=/opt/hpcc
export CUDA_PATH=$HOME/cvcuda-cudir      # cu-bridge 兼容层解析用
export PATH=$HOME/venv-cvcuda/bin:$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16
```

### 1.3 私有 toolkit root

CMake 的 CUDA 语言检测要求 `<toolkit_root>/nvvm/libdevice` 存在；fa-cudir 无此目录。
构造私有 root（不污染共享 fa-cudir）：

```bash
mkdir -p ~/cvcuda-cudir/bin ~/cvcuda-cudir/nvvm/libdevice
cp ~/fa-cudir/bin/nvcc ~/fa-cudir/bin/gnu ~/cvcuda-cudir/bin/
ln -sfn ~/fa-cudir/include ~/cvcuda-cudir/include
ln -sfn ~/fa-cudir/lib64  ~/cvcuda-cudir/lib64
```

### 1.4 构建

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_PYTHON=ON \
  -DPython_EXECUTABLE=$HOME/venv-cvcuda/bin/python \
  -DCMAKE_INSTALL_PREFIX=$HOME/cvcuda-install \
  -DCMAKE_MODULE_PATH=/opt/hpcc/tools/cu-bridge/cmake_module/hpcc \
  -DCUDA_TOOLKIT_ROOT_DIR=$HOME/cvcuda-cudir \
  -DCMAKE_CXX_FLAGS="-I/opt/hpcc/include -I/opt/hpcc/include/hcr -I/opt/hpcc/include/common -I/opt/hpcc/include/hcrand -I/opt/hpcc/include/hcsolver -I/opt/hpcc/include/hcblas" \
  -DCMAKE_C_FLAGS="-I/opt/hpcc/include -I/opt/hpcc/include/hcr -I/opt/hpcc/include/common -I/opt/hpcc/include/hcrand -I/opt/hpcc/include/hcsolver -I/opt/hpcc/include/hcblas" \
  -DCMAKE_CUDA_FLAGS="-std=c++17" \
  -DENABLE_LTO=OFF \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_SHARED_LINKER_FLAGS="-L/opt/hpcc/lib -Wl,--no-as-needed -lruntime_cu"
cmake --build build -- -j 16
```

要点（全部实测，证据链见 AGENTS.md §5）：

- `CMAKE_MODULE_PATH` 前置 SDK cu-bridge cmake 模块集（CMakeDetermineCUDACompiler 等 hpcc 适配版）。
- `CMAKE_CUDA_ARCHITECTURES=80-real` 固化在根 CMakeLists（SDK 模块注入的多架构默认值须在其后覆盖为单架构）。
- `-std=c++17` 必须显式给 CUDA 编译（SDK 模块不传播 CMAKE_CUDA_STANDARD）。
- 宿主编译需要 SDK include 目录组（bridge 头扁平包含 SDK 内部头）。
- 链接需 `-Wl,--no-as-needed -lruntime_cu`（Ubuntu 默认 --as-needed 会因链接顺序丢库）。
- **PIC 必须全局开启**（htcc `.cu.o` 默认非 PIC，隐藏符号 vtable 重定位链共享库失败）。
- **LTO 必须关闭**（gcc-11 LTO 在 libcvcuda 大链接 ICE）。
- htcc 内核编译重负载：`-j 16` 为安全上限，与其他构建任务错峰；编译建议
  `taskset -c 0-7 nice -n 10` 限核降优先。

产物：`build/lib/libcvcuda.so.0.7.0`、`build/lib/libnvcv_types.so.0.7.0`、
wheel 于 `build/python3.12/wheel/cvcuda_cu11-0.7.0+cv.cuda0.7.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
（本地版本段经 setuptools 规范化为点分形态，以 pip install 实测为准）。

## 2. 验证

### 2.1 安装

```bash
python3.12 -m venv ~/venv-cvcuda-test
~/venv-cvcuda-test/bin/pip install <wheel路径> numpy torch   # torch 仅测试数据面桥接
```

### 2.2 一键功能测试（mars/tests/run_all.sh）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_VISIBLE_DEVICES=1          # 选空闲卡；测前 ht-smi 确认
bash mars/tests/run_all.sh
```

六步：环境探针 → API 面（cvcuda 233 / nvcv 92 / `*_into` 53）→ 核心算子 vs numpy
参考数值对拍 → warp 32-lane 语义实证（OTSU/label）→ 上游 Python 套件（472 例，
已知失败白名单机制）→ 厂商参考交叉对拍（条件步，厂商 venv 在位时执行）。
日志落 `/tmp/cvcuda-tests-<ts>/`；退出码 0 = 无 FAIL。

可选环境变量：`CVCUDA_TEST_PYTHON`（测试 venv）、`CVCUDA_VENDOR_PYTHON`（厂商参考
venv）、`CVCUDA_SKIP_SUITE=1`（跳过套件步）。

### 2.3 判读

- API 面计数漂移 = 回归（与厂商参考包基线对拍）。
- 套件白名单：`test_opmatch` float32 两例（移植缺陷 KI-CVCUDA-01）+
  `test_opminarearect` 一例（厂商参考自身失败，parity）。白名单外失败 = 回归。
- warp 步失败 = 硬件/运行时 warp 语义变更信号（32-lane 子组语义回归门禁）。

## 3. 运行（Demo）

见 [samples/](samples/README.md)。最小示例（numpy → GPU → 算子 → 回读）：

```python
import numpy as np, torch, cvcuda, nvcv

class CudaBuffer: pass
h = np.random.default_rng(0).integers(0, 256, (2, 32, 48, 3), dtype=np.uint8)
dev = torch.as_tensor(h, device="cuda")
buf = CudaBuffer()
buf.__cuda_array_interface__ = dev.__cuda_array_interface__
buf.obj = dev
t = nvcv.as_tensor(buf, layout="NHWC")

out = cvcuda.flip(t, 1)                       # 水平翻转
r = cvcuda.resize(t, (2, 64, 96, 3), cvcuda.Interp.LINEAR)
g = cvcuda.cvtcolor(t, cvcuda.ColorConversion.BGR2GRAY)
result = torch.as_tensor(out.cuda()).cpu().numpy()
```

注意：`HPCC_PATH` 必须先于 `import torch` 设置（若 torch 链涉及）；数据面经
`__cuda_array_interface__` 互通，无拷贝回 host 除非显式 `.cpu()`。
# PORT-DIFF — 相对上游 v0.7.0-beta 的差异清单

移植路线：**上游 CUDA 源码直移 + cu-bridge 编译链适配**（非符号重写）。
差异基线：上游 tag `v0.7.0-beta`（CVCUDA/CV-CUDA）树级 diff（2026-12-25 复核）。
所有源码适配均为**严格前端合规/后端等价替换，不改算法语义**；证据链见根
[AGENTS.md](../../AGENTS.md) §5。

## 1. 构建系统改动（cu-bridge 适配层）

| 文件 | 改动 | 原因 |
|---|---|---|
| `CMakeLists.txt`（根） | `enable_language(CUDA)` 后钉死 `CMAKE_CUDA_ARCHITECTURES=80-real`；`CMAKE_CUDA_FLAGS` 追加 `-include cmake/htcc_coord_compat.h` | SDK cu-bridge cmake 模块在 enable_language 时注入多架构默认值，须在其后覆盖为单架构；坐标兼容头强制进所有 CUDA 编译 |
| `cmake/ConfigCUDA.cmake` | 上游 CUDA 版本解析/最低版本门 → 固定 CUDA-11 兼容面声明 + 无版本 `find_package(CUDAToolkit)` | cu-bridge 下 `nvcc --version` 报底层 GPU 编译器版本（非 CUDA x.y.z 三元组），版本解析必失败 |
| `cmake/ConfigCompiler.cmake` | 新增 `option(ENABLE_LTO)` 门控 LTO | gcc-11 LTO 在 libcvcuda 大链接 ICE（上游注释记载 gcc-9.4 同型 ICE）；交付构建 `-DENABLE_LTO=OFF` |
| `cmake/BuildPython.cmake` | ExternalProject 子构建转发 C/CXX/链接 flags、`ENABLE_LTO`、`CUDA_TOOLKIT_ROOT_DIR`、`Python_EXECUTABLE` | python 子构建须与主构建同口径解析 cu-bridge/HPCC 头与运行时支撑库闭包 |
| `src/cvcuda/priv/CMakeLists.txt` | `CUDA::cusolver/cublas/cublasLt` → `find_library(hcsolver/hcblas)`（HPCC_PATH 探测） | bridge 头把 cuSOLVER/cuBLAS API 名映射到 hpcc 栈库；CUDA toolkit 导入目标在本栈不存在 |
| 各 `CMakeLists.txt`（src/cvcuda、priv、legacy、nvcv_types/priv、util、python/*） | `CUDA::cudart_static` → `CUDA::cudart`；mod_cvcuda 的裸 `cuda` → `CUDA::cuda_driver` | 静态 cudart 目标在 cu-bridge 工具链下不可用；裸 `cuda` 在参照栈解析到系统驱动 stub 路径 |
| `python/setup.py.in` | wheel 版本段 `${VERSION}${SUFFIX}` → `${VERSION}+cv-cuda${VERSION}-hpcc3.10.2.6` | mars 版本标识（PEP 440 本地段技术例外保留 `+`；setuptools 规范化为点分形态，以 pip install 实测为准） |

## 2. 移植新增文件

| 文件 | 说明 |
|---|---|
| `cmake/htcc_coord_compat.h` | **htcc 坐标分量兼容头**（根 CMakeLists `-include` 强制进所有 CUDA 编译）：htcc 内建坐标变量（blockIdx/blockDim/threadIdx）与 dim3 均无分量运算符（`blockIdx * blockDim + threadIdx` 报错）→ 模板分量运算兼容（返回 dim3，与 CUDA 中间类型一致）；另含 `nvcv_port_detail::PortDeclval<T>`（双执行空间 declval 替身，见 §3.12） |

## 3. 源码适配（14 项，均不改算法语义）

### 3.1 内联 PTX 饱和转换 → 纯 C++ 基实现
`src/nvcv_types/include/nvcv/cuda/detail/SaturateCastImpl.hpp`：上游设备路径
`cvt.sat.*` 内联 PTX 快路径被 htcc 拒（asm 仅 32 位整型约束）→ `NVCV_CUDA_SAT_BODY`
统一走 `BaseSaturateCastImpl`（语义一致）；PTX 宏参数保留为惰性（源码兼容）。

### 3.2 `asm("trap;")` → `__trap()`
`src/cvcuda/priv/Assert.h`：NVCV_CUDA_ASSERT 失败路径的裸 trap 指令被拒 →
CUDA 设备内建 `__trap()`（可移植等价）。

### 3.3 静态 constexpr 循环构造对象 → constexpr 函数
`src/nvcv_types/include/nvcv/cuda/BorderWrap.hpp`：`ActiveMap`/`kMap`（用户提供循环
构造函数）被严格前端拒（"must be initialized by a constant expression"；g++ 同拒，
上游 EDG 宽松）→ constexpr 函数 `MapFrom(i)`（语义逐位等价：前缀活跃维计数）。

### 3.4 依赖表达式显式模板实参 → 尾随默认函数参数
`src/nvcv_types/include/nvcv/cuda/BorderWrap.hpp`：`IsOutside`/`GetIndexWithBorder`
的 `Active` 标志从模板参数改为尾随默认函数参数——htcc 拒依赖表达式（如
`kActiveDimensions[Is]`）作显式模板实参；调用点传编译期常量，-O3 折叠，语义相同。
（`BorderVarShapeWrap` 的无显式 Active 调用点不受影响。）

### 3.5 `__device__`-only 函数 decltype 中 `std::declval` → PortDeclval
`src/cvcuda/priv/OpBrightnessContrast.cu`：`std::declval` host-only 默认属性在
`__device__`-only 函数中被拒 → 兼容头 `nvcv_port_detail::PortDeclval<T>`（双执行空间、
仅声明）。注：`__host__ __device__` 函数内的 declval（MathOps.hpp 等）实测可用，未改。

### 3.6 CudaFwd.h 前向 typedef → `#include <driver_types.h>`
`src/nvcv_types/include/nvcv/detail/CudaFwd.h`：上游前向 `typedef struct CUstream_st
*CUstream` 与 bridge 宏映射（`CUstream → HCstream`）失同步（基类/派生类 exportData
签名不一致 override 失败）→ 改拉真实（bridge）驱动类型头。

### 3.7 内建坐标 → dim3 显式转换
`src/cvcuda/priv/OpLabel.cu`：`DropCast/StaticCast(threadIdx)` 无匹配（htcc 内建坐标
类型非 nvcv 注册复合类型）→ 调用点加 `static_cast<dim3>(...)`（dim3 已注册 TypeTraits；
CUDA 上为 no-op）。

### 3.8 依赖基类成员补 `Base::` 限定
`src/nvcv_types/include/nvcv/cuda/InterpolationVarShapeWrap.hpp`：`doGetValue`
（clang 严格二阶段查找；其他特化均已限定，仅此一处遗漏）→ `Base::doGetValue(c)`。

## 4. 删除/裁剪的上游文件（CI/治理，零 CI 约定）

| 文件 | 处置 |
|---|---|
| `.gitmodules` | 删除（子模块已物化于 `3rdparty/`：pybind11/dlpack；cuOSD 仅上游系统测试参考，库构建不使用；googletest/nvbench 空占位） |
| `.pre-commit-config.yaml` | 删除（本地钩子配置，不随仓推送） |
| `init_repo.sh` | 删除（上游子模块初始化脚本，物化后不再需要） |

## 5. 无实质变化的差异（说明）

- `samples/assets/`（jpg/mp4）与 `src/util/stubs/*.so`：上游为 git LFS 指针，本仓为
  LFS 实体内容——tarball diff 呈现"不同"但非代码改动。
- `README.md`：移植仓 README 为十节规范重写（上游原版备份于
  [README.orig.md](../README.orig.md)）。
- `tests/`、`bench/`、`docs/`、`docker/`、`lint/`、`cpack/`、`samples/` 源码：与上游
  逐字节一致（Python 测试套件即验证所用套件；C++ 测试/基准构建未启用）。

## 6. 适配结论（编译链）

- **cu-bridge 纯 CUDA 工程 cmake 构建首个案例**：`CMAKE_MODULE_PATH` 前置 SDK
  cu-bridge cmake 模块集 + 私有 toolkit root（补 `nvvm/libdevice`）+ 单架构钉死 +
  `-std=c++17` 显式传播 + 全局 PIC 开 + LTO 关 + `--no-as-needed` 链接闭包
  （libruntime_cu / libhccompiler / libhpcc_mathlib_host）。方法论沉淀于
  `mars-hpcc-offline-build` 技能 §7.2。
- **warp 32-lane 语义实证保持**：上游 32-lane warp 代码（threshold/label/reduce
  工具）零重写，真卡数值验证通过（见 AGENTS.md §5.17 与 mars/tests/test_warp_semantics.py）。
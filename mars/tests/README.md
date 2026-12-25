# mars/tests — 功能测试代码

一键运行（真机）：

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_VISIBLE_DEVICES=1        # 选空闲卡（ht-smi 确认）
bash mars/tests/run_all.sh
```

## 步骤与判读

| 步 | 脚本 | 判据 |
|---|---|---|
| 1 env | `test_env.py` | cvcuda/nvcv/torch 导入 + CUDA 可见 + HPCC_PATH 在位 |
| 2 api_surface | `test_api_surface.py` | 公开 API 计数 = 厂商参考基线（cvcuda 233 / nvcv 92 / `*_into` 53）+ 核心算子名在位；漂移 = 回归 |
| 3 ops_numeric | `test_ops_numeric.py` | 16 组算子 vs **独立 numpy 参考**（非上游套件复用）：精确类逐元素全等，浮点类容差内 |
| 4 warp | `test_warp_semantics.py` | warp 32-lane 语义回归门禁：OTSU vs numpy 全等 + 确定性；label 划分；5×460×640 大批量 |
| 5 suite | 上游 `tests/cvcuda/python/`（pytest） | 472 例；**已知失败白名单**：match float32 ×2（KI-CVCUDA-01）+ minarearect ×1（厂商 parity）；白名单外失败 = 回归 |
| 6 cross_vendor | `cross_vendor.sh` + `dump_ops.py` | 移植 vs 厂商参考逐算子 dump 对拍（30 算子调用，契约级；SDK 代不同非位级 oracle）；厂商 venv 不在位则 SKIP |

退出码：0 = 无 FAIL（SKIP 不影响）；1 = 存在 FAIL。日志落
`/tmp/cvcuda-tests-<ts>/`（或 `CVCUDA_TEST_LOGDIR`）。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `CVCUDA_TEST_PYTHON` | `~/venv-cvcuda-test/bin/python` | 测试 venv（移植 wheel + torch 数据面） |
| `CVCUDA_VENDOR_PYTHON` | `~/venv-cvcuda-vendor/bin/python` | 厂商参考 venv（交叉对拍） |
| `CUDA_VISIBLE_DEVICES` | `1` | GPU 选择 |
| `HPCC_PATH` | `/opt/hpcc` | SDK 路径（runner 自动 export；**先于 import torch**） |
| `CVCUDA_SKIP_SUITE` | `0` | `1` = 跳过套件步 |
| `CVCUDA_TEST_LOGDIR` | `/tmp/cvcuda-tests-<ts>` | 日志目录 |

## 公用工具

`cvcuda_test_util.py`：自包含数据面工具（numpy → torch CUDA buffer →
`__cuda_array_interface__` → `nvcv.Tensor`，与上游套件同口径；torch 仅测试桥接）。

## 条件注释（运行前提）

- 需 Mars GPU 空闲卡 + HTHPCC SDK（cu-bridge 运行时库在 `LD_LIBRARY_PATH`）。
- 测试 venv 需移植 wheel（`pip install cvcuda_cu11-*.whl`）+ numpy + torch；
  套件步另需 pytest。
- 交叉对拍步需厂商参考 venv（air-gapped 机既有环境）；不在位自动 SKIP，不算失败。
- 共享机纪律：`flock /home/test/.gpu-test.lock` 排队 + 测前 `ht-smi` 确认空闲。
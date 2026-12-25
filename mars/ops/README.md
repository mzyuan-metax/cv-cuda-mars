# ops/ — 算子测试明细

算子库项目类型目录（§6A.9）：算子测试脚本与算子测试报告明细。

## 明细索引

- **算子测试脚本**：`mars/tests/test_ops_numeric.py`（16 组独立 numpy 参考数值
  对拍）+ `mars/tests/test_warp_semantics.py`（warp 敏感算子回归）+
  `mars/tests/dump_ops.py`（逐算子确定性 dump，厂商交叉对拍用）。
  一键入口 `mars/tests/run_all.sh`（用法见 [tests/README.md](../tests/README.md)）。
- **算子测试报告**：
  - 覆盖总结（四态）：[reports/ops-coverage.md](../reports/ops-coverage.md)
  - 逐项验证数据：根 [AGENTS.md](../../AGENTS.md) §6（真卡实测）与
    [docs/PORT-HISTORY.md](../docs/PORT-HISTORY.md)
- **上游算子测试套件**：树内 `tests/cvcuda/python/test_op*.py`（52 文件，
  53 算子参数化矩阵）——runner 第 5 步直接驱动（白名单机制）。

## 数值契约速查（真机钉死，2026-12-25）

| 算子 | 契约 | 判据 |
|---|---|---|
| flip | H/V/HV 轴翻转 | 逐元素全等 |
| convertto | saturate(v×scale+offset)；F32→U8 round-half-even | 整数/越界值全等 |
| cvtcolor BGR2GRAY | BT.601：rint(0.114B+0.587G+0.299R) | atol=1 |
| brightness_contrast | shift + b×(center + c×(p−center))，饱和 | 全等（整数值参数） |
| threshold | BINARY: p>t→maxval；TRUNC: min(p,t)；OTSU: 类间方差最大 | 全等（vs numpy OTSU） |
| gaussian | 归一化离散高斯 exp(−d²/2σ²) 可分离卷积 | atol=1（冲激响应钉死） |
| median_blur | 中值滤波，edge-padding 边界 | 全等（vs numpy） |
| morphology | 3×3 min/max 滤波（ERODE/DILATE） | 集合级全等 |
| histogram | 256 bin 计数 | 全等（vs bincount） |
| center_crop | crop_size=(W,H)，中心偏移 floor | 全等 |
| resize NEAREST | src = floor(dst × src_size/dst_size) | 全等（整数比 + 1.5x） |
| label | 连通域划分（4/8-连通） | 划分等价（不约束编号） |
| findhomography | 单应矩阵（hcsolver syevj） | 点映射重投影 atol=1e-3 |
# KNOWN-ISSUES — 已知问题与规避

集中记录运行时/功能性已知问题（现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 →
状态）。编译期坑与规避见根 [AGENTS.md](../../AGENTS.md) §5（17 项，均已规避）。
与"不支持项"（能力缺口）分开：能力缺口见 [reports/](../reports/) 清单。

## KI-CVCUDA-01：pairwise matcher（match）float32 输入距离计算 NaN

- **现象**：`cvcuda.match` 对 float32 特征集输出哨兵值——L1 距离 = FLT_MAX
  （`TypeTraits<float>::max` 原值）、L2 距离 = sqrt(FLT_MAX) = 2^64，匹配索引 = -1；
  L1/L2 范数均受影响、与样本数无关。uint8 特征全正常（含缓存/直接两条分发路径）。
- **定位**：PointT<float,NB> **缓存分发路径**——连续 float32 点恒走 NB=32/128 缓存
  路径（strides 字节 ≥ minStride 判据），uint8（numDim=6）走 NB=0 直接路径（正常）；
  uint8 缓存路径（numDim=4 强制 NB=32）实测正常 → 缺陷限定点缓存路径的 float32 形态。
  症状机理：距离累加器从未更新——float32 距离计算产出 NaN（`NaN < sentinel` 永假 →
  哨兵保留）。
- **已排除**：设备原语 fma/sqrt/abs 独立探针全对；CUB BlockReduce/BlockRadixSort 路径
  经 uint8 缓存用例验证正常；warp shuffle 语义无关（matcher 无 shuffle）。
- **根因**：未闭环。残余嫌疑：PointT<float,32> 的 load（3 索引 ptr 非零末维）/
  operator[] 重解释在 htcc 下的行为——深度调试受共享机负载制约未闭环。
- **规避**：match 算子使用 uint8 特征（功能完全正常）；float32 特征暂不可用。
- **影响版本**：v0.7.0-beta 全分支。
- **是否上游缺陷**：否（厂商参考包同用例通过，471/1 基线）。
- **证据**：上游套件 `test_opmatch` float32 两例失败（469/472 中的 2 例）；
  判别实验与哨兵值取证见 AGENTS.md §6「失败定性」。
- **状态**：待深挖（修复属后续迭代；`mars/tests/run_all.sh` 套件步白名单登记）。

## KI-CVCUDA-02：rotate 非零角度行为待核（2026-12-25 功能测试轮新登记）

- **现象**：真机探针中 `cvcuda.rotate(src, 90/180/270, shift=(0,0), NEAREST)` 对
  8×8 标记图与 4×4 ramp 的输出与输入一致（角度疑似不生效）；`rotate(0°)` 恒等正常。
- **初判**：待核——可能为调用约定误用（shift/枢轴语义），或移植/上游行为。
  判别路径：① 厂商参考 venv 同输入对拍（parity 判定）；② 上游
  `test_oprotate` 为 API 契约测试（无内容断言），无既有 oracle。
- **状态**：待深挖（`mars/tests/test_ops_numeric.py` rotate 组登记 0° 恒等 + 180°
  双向翻转断言；180° 断言失败即升级定界）。

## 历史已规避（编译期，指引）

构建链 17 项坑（CUDA 版本解析/严格前端/PIC/LTO/链接闭包/坐标兼容头等）全部已规避
并固化在构建树与 AGENTS.md §5——不在本文件重复；新增运行时问题才入本文件。
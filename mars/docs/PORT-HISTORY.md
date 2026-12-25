# PORT-HISTORY — 版本移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-21/22 | CV-CUDA 0.7.0-beta（tag `11d40a4`） | hpcc 3.10.2.6 | 构建系统 8 项 + 源码适配 8 项 + `htcc_coord_compat.h`（明细 [PORT-DIFF.md](PORT-DIFF.md)）；cu-bridge 纯 CUDA cmake 构建首个案例 | 无（基线交付；LTO 关/PIC 开为正确性口径非优化项） | 全量构建通过；API 面 233/92/53 与厂商参考一致；上游套件 469/472（白名单外零失败）；边缘探针全过；warp 32-lane 语义实证 | main + 0.7.0-beta / tag v0.7.0-beta |
| 2026-12-25 | 同上（树级 diff 复核，上游无漂移） | 同上 | 无源码改动；`mars/` 规范落地（docs/reports/tests/benchmarks/samples/PERF/QUICK_START/ENV/PROMPT）+ README 中英双版 + 独立 numpy 参考数值对拍套件 + 厂商交叉对拍 runner | 无 | `mars/tests/run_all.sh` 六步闭环（见 AGENTS.md §6 与 reports/） | 同上（增量提交） |

## 转支持记录

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| 上游 32-lane warp 代码（threshold/label/reduce 工具）在 warpSize=64 硬件的兼容性 | 2026-12-21 移植前：初判 64-lane warp 硬件需重写 32-lane shuffle 代码 | 2026-12-22 v0.7.0-beta | 真机探针裁决：Mars 硬件保持 32-lane shuffle 子组语义（mask=0xffffffff → 独立 32-lane 组，shfl_up/down/xor 与 NVIDIA 32-lane 一致；warpSize=64 仅报告值） | 零重写（策略 A：保 32 组语义） | threshold OTSU/label 真卡数值精确 + 确定性回归（`mars/tests/test_warp_semantics.py`）；跨项目 2/2（cv-cuda + AutoDock-GPU）→ gpu-specs 正文晋升 | 孤儿单提交 365f3ad |

## 反哺去向（§0.10 追溯）

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-22 | ② 平台 | `mars-hpcc-gpu-specs` | warp 32-lane 子组语义探针裁决（与 AutoDock-GPU 跨项目 2/2 → 正文晋升，用户已批） |
| 2026-12-22 | ② 平台 | `mars-hpcc-offline-build` §7.2 | cu-bridge 纯 CUDA 工程 cmake 构建方法论（私有 toolkit root/单架构钉死/std=c++17 传播/PIC/LTO/链接闭包） |
| 2026-12-25 | ① 项目 | `mars-hpcc-cv-cuda` | 本轮功能测试闭环结论（数值对拍套件/交叉对拍 runner/rotate 待核项/四态清单）——技能稿 `skill-update-SKILL.md` 交 lead 双写 |
| 2026-12-25 | ③ 规范 | （建议记录） | runner 已知失败白名单机制（套件步对登记在案缺陷的 PASS 判读）——总规范建议，仅记录 |
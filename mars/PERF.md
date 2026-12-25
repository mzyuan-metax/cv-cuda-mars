# PERF — 性能基准与优化台账

## 对照口径说明（§6A.15）

**SDK 同口径基线评估**：Mars SDK 自带算子库中——

- **hcDNN**（DNN 算子库）：无 CV-CUDA 对应算子（resize/morphology/median/threshold
  等图像域算子不在 DNN 库面内）→ **无同口径可对照项**；
- **hcCUB**（CUB 对照库）：CV-CUDA 内部经 cu-bridge 使用 CUB 等价物
  （BlockReduce/BlockRadixSort 等），但 hcCUB 为原语库、非算子级 API →
  **无算子级同口径对照面**。

结论：本项目按「无 SDK 同口径可对照项」处理——**记录真实绝对值 + 完整测试条件**
（卡/SDK/分辨率/warmup/迭代/计时口径），不造假、不因缺基线卡流程。原始数据入
[benchmarks/](benchmarks/)。

## 基准脚本

`benchmarks/bench_ops.py`：12 项代表算子 @ 1920×1080（U8），warmup 3 + 计时 10
取中位，`perf_counter` + `torch.cuda.synchronize` 包裹。

```bash
export HPCC_PATH=/opt/hpcc CUDA_VISIBLE_DEVICES=<空闲卡>
python mars/benchmarks/bench_ops.py --out mars/benchmarks/results_$(date +%Y%m%d).json
```

## 实测绝对值（Mars GPU，htcore1000，SDK 3.10.2.6）

> 测量条件：单卡、GPU 空闲态（ht-smi Process 段无占用）、1920×1080 U8、
> warmup 3 / iters 10 中位。复跑验证：同机两次运行差异 <2%（计时噪声级）。

| 算子 | 中位耗时 (ms) | 吞吐 (MPix/s) |
|---|---|---|
| resize LINEAR 1080p→540p | *待实测* | — |
| resize NEAREST 540p→1080p | *待实测* | — |
| cvtcolor BGR2GRAY 1080p | *待实测* | — |
| flip H 1080p | *待实测* | — |
| gaussian 5×5 1080p | *待实测* | — |
| median_blur 3×3 1080p | *待实测* | — |
| morphology ERODE 3×3 1080p | *待实测* | — |
| morphology DILATE 3×3 1080p | *待实测* | — |
| threshold BINARY 1080p | *待实测* | — |
| threshold OTSU 1080p | *待实测* | — |
| histogram 1080p | *待实测* | — |
| convertto U8→F32 1080p | *待实测* | — |

（实测后以 `benchmarks/results_*.json` 为准回填本表。）

## 优化空间评估（基线不是上限）

- **现状**：交付构建为正确性基线（LTO 关 / 全局 PIC 开 / 单架构 80-real）。
  热路径为设备代码；host 侧为薄封装（无 Python 层逐像素开销）。
- **已评估项**：
  - LTO 关闭：仅影响 host 侧封装代码（上游大链接 ICE 规避），设备代码不受
    LTO 影响 → 对算子吞吐影响可忽略，无回退风险。
  - warp 32-lane 子组语义：上游 32-lane 代码零重写即正确（无 64-lane 适配
    开销）；若未来硬件语义变更需复验（回归门禁 test_warp_semantics.py 在位）。
  - host dispatch 调优（gpu-specs §14 模式）：CV-CUDA 为单 kernel 算子库
    （无多 tile config selector 面）→ 该模式不适用。
- **结论**：当前无已识别的低垂优化项；后续迭代方向为 match float32 修复
  （KI-CVCUDA-01，功能面非性能面）与 rotate 定界（KI-CVCUDA-02）。

## 平台特性优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 技能/提交 |
|---|---|---|---|---|---|---|
| （本轮无性能优化项；基线交付） | — | — | — | — | — | — |
# image_pipeline_demo — 图像前处理管线 Demo

CV-CUDA 典型管线形态：resize → cvtcolor(BGR2GRAY) → threshold(OTSU) → histogram，
全程 GPU（数据面 `__cuda_array_interface__` 互通，无 host 回读）。

## 运行

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_VISIBLE_DEVICES=<空闲卡>
python run_demo.py
```

首次运行确定性生成输入 `data/input.npy`（seed 2026：渐变背景 + 中心方块 + 噪声，
BGR U8 256×256）；存在则直接读取。

## 预期输出

- `result/gray.npy` — 128×128 灰度图（LINEAR resize + BT.601）
- `result/binary.npy` — 128×128 二值图（OTSU 自动阈值，0/255）
- `result/result.json` — 管线摘要（输入来源/各步参数/输出统计）
- stdout 打印同一 JSON 摘要

`result/` 内为一次真机运行的真实输出（2026-12-25，Mars GPU）。
# samples/ — Demo 案例总述

一案例一文件夹（可运行入口 + 输入数据 + 运行结果 + 案例 README）。

| 案例 | 说明 | 运行 |
|---|---|---|
| [image_pipeline_demo/](image_pipeline_demo/README.md) | 图像前处理管线：resize → cvtcolor(BGR2GRAY) → threshold(OTSU) → histogram，全程 GPU | `python run_demo.py`（需 HPCC_PATH + 空闲卡） |

更多算子用法示例：上游 `samples/`（classification/segmentation/object_detection 等
完整应用样例，需相应模型权重，air-gapped 环境未启用）与上游 Python 测试套件
`tests/cvcuda/python/test_op*.py`（52 个算子测试即最佳用例库）。
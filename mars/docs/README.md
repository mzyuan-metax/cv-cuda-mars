# docs/ 索引

| 文件 | 内容 |
|---|---|
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游 v0.7.0-beta 的差异清单（构建系统 8 项 + 源码适配 8 项 + 新增/删除文件 + 适配结论） |
| [PORT-HISTORY.md](PORT-HISTORY.md) | 版本移植记录（表格化）+ 转支持记录 + 反哺去向 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（KI-CVCUDA-01 match float32 / KI-CVCUDA-02 rotate 待核） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游同步追踪与候选 tag 决策记录 |

## 测试脚本用法

一键运行：`bash mars/tests/run_all.sh`（详见 [mars/tests/README.md](../tests/README.md)
与 [QUICK_START.md](../QUICK_START.md) §2）。六步：环境探针 / API 面 / 算子数值对拍 /
warp 语义 / 上游套件（白名单机制）/ 厂商交叉对拍（条件）。

## 项目用法

超出根 README 代码块与 QUICK_START 的专题用法：

- 数据面互通：numpy → `__cuda_array_interface__` → `nvcv.as_tensor`（DLPack 兼容），
  算子输出回读 `.cuda()` + array interface（见 `mars/tests/cvcuda_test_util.py` 参考实现）。
- 算子参数张量（threshold thresh/maxval、brightness_contrast 四参数）：F64/F32
  layout "N" 张量，支持 per-sample 广播（shape (batch,) 或 (1,) 标量）。
- 图像格式族：U8/U16/S8/S16/S32/F16/F32/F64 + 色彩格式（NV12/YUYV 等）经
  `nvcv.Format`；张量 layout HWC/NHWC/HW/N 等。
- 上游 Python 测试套件（`tests/cvcuda/python/`，59 文件）即最佳用例库——每算子
  `test_op*.py` 含参数化形状/类型/布局矩阵。
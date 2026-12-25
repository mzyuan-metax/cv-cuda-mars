# 函数 API 覆盖清单（api-coverage）

覆盖类别：**函数 API**（cvcuda + nvcv Python 模块公开 API 面）。
状态四态：支持（✅）/ 不支持（❌）/ 初判不支持（⏳）/ 转支持（⬆️）。

## 结论

**支持率 100%（325/325 公开 API 在位且与厂商参考包完全一致）**：

| 模块 | 公开 API（dir 非下划线） | 状态 |
|---|---|---|
| cvcuda | **233**（含 53 个 `*_into` 变体、42 个类/枚举、as_tensor/as_image 等 helper、53 算子函数） | ✅ 与厂商参考完全一致 |
| nvcv | **92**（Tensor/Image/Stream/Format/Type/DLPack 数据面） | ✅ 与厂商参考完全一致 |

回归门禁：`mars/tests/test_api_surface.py`（计数漂移 = FAIL；核心算子名在位抽查）。

## 支持清单（✅，按族）

### cvcuda 算子函数（53 + 53 `*_into`）

逐算子见 [ops-coverage.md](ops-coverage.md)（算子面即 API 面主体）。
`*_into` 变体（53 个）：out-parameter 形态（调用方预分配 dst），上游套件
逐算子覆盖（test_op* 内 `*_into` 用例）+ `mars/tests` into 冒烟
（flip_into/threshold_into 数值验证）。

### cvcuda 数据面/helper

| API | 状态 | 说明 |
|---|---|---|
| as_tensor / as_tensors | ✅ | `__cuda_array_interface__`/DLPack 数据面入口 |
| as_image / as_images | ✅ | 图像面入口 |
| reshape | ✅ | 张量 reshape |
| Stream | ✅ | 流对象（套件 multi_stream 测试） |
| Tensor | ✅ | 张量构造（shape/dtype/layout） |
| cache_size / clear_cache | ✅ | 缓存管理 |
| cuda | ✅ | 设备查询 |

### cvcuda 枚举/类型（42 类/枚举）

ThresholdType（7 值）/ Interp（10 值）/ MorphologyType（4 值）/
ColorConversion（全色彩空间码）/ Norm / Matcher / ConnectivityType /
LABEL / LabelMaskType / BlurBoxI / 格式与类型常量族（U8..F64、NV12/YUYV
等色彩格式记号）——全部 ✅（与厂商参考一致；套件逐枚举覆盖）。

### nvcv（92）

| 族 | 状态 | 说明 |
|---|---|---|
| Tensor / Image | ✅ | 数据面对象（套件 test_tensor*/test_image* 覆盖） |
| Format / Type | ✅ | 格式/类型枚举（test_imgformat/test_datatype 覆盖） |
| Rect / Size / Point 等几何类型 | ✅ | test_rect 等覆盖 |
| Stream（cuda.Stream） | ✅ | test_multi_stream 覆盖 |
| as_tensor / as_image | ✅ | 数据面入口 |
| 其余公开面 | ✅ | 计数与厂商参考完全一致（92） |

## 不支持清单（❌）

无。API 面与厂商参考包零差异（233/92/53 三计数全等）。

## 初判不支持（⏳）/ 转支持（⬆️）

无 API 面缺口。行为级已知缺陷（match float32 / rotate 待核）登记于
[ops-coverage.md](ops-coverage.md)「初判不支持」节，属算子行为面非 API 在位性。
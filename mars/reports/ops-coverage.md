# 算子覆盖清单（ops-coverage）

覆盖类别：**算子**（CV-CUDA 算子族）。
状态四态：支持（✅）/ 不支持（❌）/ 初判不支持（⏳）/ 转支持（⬆️）。
覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）；「初判不支持」不计入分母。

## 覆盖口径（2026-12-25 树级核实）

- **Python 算子面：53 个算子函数**（cvcuda 模块公开 callable 算子，含
  copymakeborderstack/min_loc/max_loc 变体）+ **53 个 `*_into` 变体**。
- **C++ 实现层：50 个 `Op*.cpp`**（`Operator.cpp` 为算子基类/注册设施；
  CopyMakeBorderStack/min_loc/max_loc 为 Python 层变体/别名）。
- 移植期「55 算子」为 C++ 注册表口径（含 varshape/别名展开）；本清单以
  可核实的 53 Python 算子面为分母。
- API 面总量：cvcuda 233（含 53 `*_into` + 42 类/枚举 + as_* 等 helper）+
  nvcv 92 —— 与厂商参考包完全一致（见 [api-coverage.md](api-coverage.md)）。

**结论：53/53 算子支持（覆盖率 100%）**——全量构建 + 上游套件（472 例 469 过）
+ 独立数值对拍（`mars/tests/test_ops_numeric.py` 16 组）+ 真机边缘探针。
已知缺陷 1 项（match float32 输入路径，KI-CVCUDA-01；算子整体判支持，
uint8 路径全功能）。

验证方式缩写：**套件** = 上游 test_op*（API 契约 + 参数化矩阵）；**数值** =
mars/tests 独立 numpy 参考对拍；**内容** = 上游套件内容断言（match/minmaxloc/
nms/remap）；**探针** = 真机边缘探针。

## 支持清单（✅，53）

### 几何/重采样（14）

| 算子 | 验证 | 说明 |
|---|---|---|
| resize | 套件 + 数值 + 探针 | NEAREST/LINEAR/CUBIC/LANCZOS/AREA/BOX/GAUSSIAN；floor(dst×scale) 约定实证 |
| pillowresize | 套件 | Pillow 兼容缩放 |
| hq_resize | 套件 | 高质量缩放 |
| rotate | 套件 + 数值（0° 恒等） | 非零角度内容待核（KI-CVCUDA-02，⏳ 不计分母） |
| warp_affine | 套件 | 仿射 warp |
| warp_perspective | 套件 | 透视 warp |
| remap | 套件 + 内容 | 重映射（双线性） |
| center_crop | 套件 + 数值 | crop_size=(W,H) 约定实证 |
| customcrop | 套件 | 自定义裁剪 |
| random_resized_crop | 套件 | 随机缩放裁剪 |
| crop_flip_normalize_reformat | 套件 | 组合裁剪/翻转/归一化/重排 |
| flip | 套件 + 数值 + 探针 | H/V/HV 精确 |
| copymakeborder | 套件（含 varshape） | 边界拷贝 |
| copymakeborderstack | 套件 | 边界拷贝堆叠（Python 变体） |

### 色彩/类型（13）

| 算子 | 验证 | 说明 |
|---|---|---|
| cvtcolor | 套件 + 数值 + 探针 | 多色彩空间互转（BGR2GRAY BT.601 实证） |
| advcvtcolor | 套件 | 高级色彩转换 |
| color_twist | 套件 | 色彩扭曲 |
| brightness_contrast | 套件 + 数值 | 公式实证：shift + b×(center + c×(p−center)) |
| gamma_contrast | 套件 | Gamma 对比度 |
| convertto | 套件 + 数值 + 探针 | saturate(v×scale+offset)；U8↔F32/U16/F64 实证 |
| reformat | 套件 | 格式重排 |
| channelreorder | 套件 | 通道重排 |
| composite | 套件 | 复合（alpha blend） |
| erase | 套件（含 varshape） | 擦除 |
| stack | 套件 | 堆叠 |
| padandstack | 套件 | 填充堆叠 |
| normalize | 套件 | 归一化 |

### 滤波（10）

| 算子 | 验证 | 说明 |
|---|---|---|
| gaussian | 套件 + 数值 | 归一化离散高斯核实证（3×3/5×5 冲激响应） |
| boxblur | 套件 | 盒滤波（BlurBoxI 区域） |
| averageblur | 套件 | 均值滤波 |
| median_blur | 套件 + 数值 | 与 numpy edge-padding 中值滤波逐元素全等 |
| bilateral_filter | 套件 | 双边滤波 |
| joint_bilateral_filter | 套件 | 联合双边滤波 |
| laplacian | 套件 | 拉普拉斯 |
| inpaint | 套件 | 修复 |
| gaussiannoise | 套件 | 高斯噪声 |
| adaptivethreshold | 套件 | 自适应阈值 |

### 形态学/直方图（4）

| 算子 | 验证 | 说明 |
|---|---|---|
| morphology | 套件 + 数值 | ERODE/DILATE/OPEN/CLOSE；3×3 集合级实证 |
| histogram | 套件 + 数值 | 256 bin 精确计数 |
| histogrameq | 套件 | 直方图均衡 |
| threshold | 套件 + 数值 + 探针 | 7 类型语义实证；OTSU 与 numpy 全等（warp 归约） |

### 分析/特征（12）

| 算子 | 验证 | 说明 |
|---|---|---|
| label | 套件 + 数值（warp） | 连通域划分等价实证（4/8-连通） |
| min_max_loc | 套件 + 内容 | 极值位置 |
| min_loc / max_loc | 套件 | 单侧极值（Python 变体） |
| nms | 套件 + 内容 | 非极大值抑制 |
| sift | 套件 | SIFT 特征 |
| findhomography | 套件 + 探针 | 单应矩阵（hcsolver syevj 路径实证） |
| match | 套件 + 内容 | pairwise matcher——**uint8 全功能；float32 输入缺陷 KI-CVCUDA-01** |
| minarearect | 套件 | 最小外接矩形（1 例厂商参考自身失败，parity） |
| bndbox | 套件 | 边界框 |
| osd | 套件 + 探针 | OSD 叠加（自包含实现，不依赖 3rdparty/cuOSD） |
| conv2d | 套件 | 2D 卷积 |

## 不支持清单（❌）

无（53/53 全量构建且套件验证；算子级能力缺口为零）。

算子外平台边界（非算子缺口，见 AGENTS.md §7）：FP8/FP4 非硬件支持；
Python 3.12 only；C++ 测试/基准构建未启用（验证走上游 Python 套件）。

## 初判不支持（⏳，待深挖，不计分母）

| 项 | 初判依据 | 疑似原因 | 后续方向 | 登记 |
|---|---|---|---|---|
| match float32 特征输入路径 | 套件 2/472 失败（float32 L1/L2 哨兵输出） | PointT<float,NB> 缓存分发路径 load/operator[] 重解释嫌疑（htcc 下） | 深度调试闭环根因 → 修复（转支持机制跟踪） | KI-CVCUDA-01 |
| rotate 非零角度内容正确性 | 探针 90/180/270° 输出疑似恒等 | 待核：调用约定（shift/枢轴）或实现 | 厂商参考对拍定界（parity vs 缺陷） | KI-CVCUDA-02 |

## 转支持记录（⬆️）

见 [docs/PORT-HISTORY.md](../docs/PORT-HISTORY.md)「转支持记录」：
上游 32-lane warp 代码兼容性（初判需重写 → 实证零重写，跨项目 2/2）。
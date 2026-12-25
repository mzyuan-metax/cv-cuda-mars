"""warp 32-lane 语义实证（Mars 硬件行为回归门禁）。

背景（mars-hpcc-gpu-specs 探针裁决 + cv-cuda-mars 移植实证）：
Mars 硬件保持 32-lane shuffle 子组语义（mask=0xffffffff → 独立 32-lane 组，
shfl_up/down/xor 与 NVIDIA 32-lane warp 一致；warpSize=64 仅为报告值）。
上游 CV-CUDA 的 32-lane warp 代码（threshold OTSU 直方图归约 / label warp 投票 /
reduce 工具）因此无需重写。本测试以 warp 敏感算子的数值结果做回归门禁：
若硬件/运行时 warp 语义变更，OTSU/label 的跨 lane 归约会出错 → 本测试失败。

判据：
  1. threshold OTSU|BINARY 输出 == numpy OTSU（双峰分布，逐元素全等）
  2. OTSU 确定性：同输入两次运行全等
  3. label 连通域划分正确（warp 投票路径）且确定性
  4. threshold BINARY 大批量（5×460×640，与上游套件同规模）== numpy
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cvcuda_test_util as U  # noqa: E402

import cvcuda  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok   {name}")
    else:
        FAILURES.append(name)
        print(f"  FAIL {name} {detail}")


def numpy_otsu_threshold(values):
    """numpy OTSU 阈值（256 bin，类间方差最大）。"""
    hist = np.bincount(values.astype(np.int64), minlength=256).astype(np.float64)
    total = hist.sum()
    mu_t = (np.arange(256) * hist).sum() / total
    best_t, best_v, w0, csum = -1, -1.0, 0.0, 0.0
    for i in range(256):
        w0 += hist[i]
        csum += i * hist[i]
        if w0 == 0:
            continue
        w1 = total - w0
        if w1 == 0:
            break
        mu0 = csum / w0
        mu1 = (mu_t * total - csum) / w1
        v = w0 * w1 * (mu0 - mu1) ** 2
        if v > best_v:
            best_v, best_t = v, i
    return best_t


def t_otsu():
    rng = np.random.default_rng(7)
    bim = np.concatenate([rng.integers(30, 70, 3000), rng.integers(160, 220, 3000)]).astype(np.uint8)
    img = bim.reshape(60, 100, 1)
    t = U.to_nvcv_tensor(img, "NHWC")
    th = U.scalar_param(0.0)
    mv = U.scalar_param(255.0)
    tt = cvcuda.ThresholdType.OTSU | cvcuda.ThresholdType.BINARY
    got = U.to_cpu_numpy(cvcuda.threshold(t, th, mv, tt)).reshape(-1)
    got2 = U.to_cpu_numpy(cvcuda.threshold(t, th, mv, tt)).reshape(-1)
    ref_t = numpy_otsu_threshold(bim)
    ref = np.where(bim > ref_t, 255, 0).astype(np.uint8)
    check("otsu[vs numpy]", np.array_equal(got, ref),
          f"numpy_t={ref_t} diff={int((got != ref).sum())}")
    check("otsu[determinism]", np.array_equal(got, got2))
    # 三峰 + 偏斜分布
    bim2 = np.concatenate([rng.integers(10, 30, 1000), rng.integers(100, 130, 500),
                           rng.integers(200, 250, 4000)]).astype(np.uint8)
    t2 = U.to_nvcv_tensor(bim2.reshape(55, 100, 1), "NHWC")
    g2 = U.to_cpu_numpy(cvcuda.threshold(t2, U.scalar_param(0.0), U.scalar_param(255.0), tt)).reshape(-1)
    r2 = np.where(bim2 > numpy_otsu_threshold(bim2), 255, 0).astype(np.uint8)
    check("otsu[trimodal]", np.array_equal(g2, r2), f"diff={int((g2 != r2).sum())}")


def t_label_warp():
    # 多连通块（warp 投票/归约路径）
    lab = np.zeros((32, 32, 1), dtype=np.uint8)
    lab[2:6, 2:6, 0] = 1
    lab[10:12, 20:30, 0] = 1
    lab[20:28, 3:9, 0] = 1
    lab[25, 25, 0] = 1
    t = U.to_nvcv_tensor(lab, "NHWC")
    r = cvcuda.label(t)
    arr = U.to_cpu_numpy(r[0])
    labels = arr.reshape(arr.shape[-3], arr.shape[-2])  # (1,32,32,1) -> (32,32)
    arr1 = U.to_cpu_numpy(cvcuda.label(t)[0])
    g1 = arr1.reshape(arr1.shape[-3], arr1.shape[-2])
    check("label[determinism]", np.array_equal(labels, g1))
    groups = {}
    for y in range(32):
        for x in range(32):
            groups.setdefault(int(labels[y, x]), set()).add((y, x))
    sizes = sorted(len(v) for k, v in groups.items() if k != 0)
    # 输入块：4x4=16、2x10=20、8x6=48、单像素=1
    check("label[4 components sizes]", sizes == [1, 16, 20, 48], f"got={sizes}")


def t_binary_large():
    # 与上游套件同规模：5×460×640（多 block/warp 归约路径）
    rng = np.random.default_rng(11)
    big = rng.integers(0, 256, (5, 460, 640, 1), dtype=np.uint8)
    t = U.to_nvcv_tensor(big, "NHWC")
    thr = U.scalar_param(128.0, (5,))
    mv = U.scalar_param(255.0, (5,))
    got = U.to_cpu_numpy(cvcuda.threshold(t, thr, mv, cvcuda.ThresholdType.BINARY))
    ref = np.where(big > 128, 255, 0).astype(np.uint8)
    check("threshold[BINARY 5x460x640]", np.array_equal(got, ref))


def main():
    for t in [t_otsu, t_label_warp, t_binary_large]:
        print(f"-- {t.__name__}")
        try:
            t()
        except Exception as e:
            FAILURES.append(t.__name__)
            print(f"  FAIL {t.__name__} raised {type(e).__name__}: {str(e)[:120]}")
    if FAILURES:
        print(f"RESULT: warp FAIL {len(FAILURES)} failures: {FAILURES}")
        sys.exit(1)
    print("RESULT: warp PASS 32-lane semantics regression (otsu/label/binary)")


if __name__ == "__main__":
    main()

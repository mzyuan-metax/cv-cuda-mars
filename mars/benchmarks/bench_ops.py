"""cv-cuda-mars 算子性能基准（SDK 同口径第一基线采集）。

测量口径：warmup 3 次 + 计时 10 次取中位；torch.cuda.synchronize 包裹；
固定输入（种子确定性）。单位 ms/调用 + MPix/s。

用法（真机）:
  export HPCC_PATH=/opt/hpcc CUDA_VISIBLE_DEVICES=<空闲卡>
  python mars/benchmarks/bench_ops.py [--out results.json]
"""
import argparse
import json
import time

import numpy as np

import torch

import cvcuda
import nvcv

W, H = 1920, 1080


class _Buf:
    __cuda_array_interface__ = None
    obj = None


def _td(d):
    if d == np.uint16: return np.int16
    if d == np.uint32: return np.int32
    if d == np.uint64: return np.int64
    return d


def gpu(h, layout="HWC"):
    td = _td(h.dtype)
    hh = h if h.dtype == td else h.astype(td)
    dev = torch.as_tensor(hh, device="cuda")
    b = _Buf()
    b.__cuda_array_interface__ = dev.__cuda_array_interface__
    b.__cuda_array_interface__["typestr"] = h.dtype.str
    b.obj = dev
    shape = b.__cuda_array_interface__["shape"]
    if len(shape) < len(layout):
        shape = (1,) * (len(layout) - len(shape)) + shape
    b.__cuda_array_interface__["shape"] = shape
    return nvcv.as_tensor(b, layout=layout)


def scalar_t(v, shape=(1,), dtype=np.float64):
    return gpu(np.full(shape, v, dtype=dtype), "N")


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench_results.json")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    t_img = gpu(img, "HWC")
    t_img_dn = gpu(img[::2, ::2], "HWC")  # 960x540
    mpix = W * H / 1e6

    res = {}
    res["resize_linear_dn_1080p_to_540p"] = bench(lambda: cvcuda.resize(t_img, (540, 960, 3), cvcuda.Interp.LINEAR))
    res["resize_nearest_up_540p_to_1080p"] = bench(lambda: cvcuda.resize(t_img_dn, (1080, 1920, 3), cvcuda.Interp.NEAREST))
    res["cvtcolor_bgr2gray_1080p"] = bench(lambda: cvcuda.cvtcolor(t_img, cvcuda.ColorConversion.BGR2GRAY))
    res["flip_h_1080p"] = bench(lambda: cvcuda.flip(t_img, 0))
    res["gaussian_5x5_1080p"] = bench(lambda: cvcuda.gaussian(t_img, (5, 5), (1.5, 1.5), cvcuda.Border.REFLECT101))
    res["median_blur_3x3_1080p"] = bench(lambda: cvcuda.median_blur(t_img, (3, 3)))
    ws = gpu(np.zeros((H, W, 3), dtype=np.uint8), "HWC")
    res["morphology_erode_3x3_1080p"] = bench(lambda: cvcuda.morphology(t_img, cvcuda.MorphologyType.ERODE, (3, 3), (-1, -1), iteration=1, border=cvcuda.Border.REFLECT101, workspace=ws))
    res["morphology_dilate_3x3_1080p"] = bench(lambda: cvcuda.morphology(t_img, cvcuda.MorphologyType.DILATE, (3, 3), (-1, -1), iteration=1, border=cvcuda.Border.REFLECT101, workspace=ws))
    res["threshold_binary_1080p"] = bench(lambda: cvcuda.threshold(t_img[..., :1], scalar_t(128.0), scalar_t(255.0), cvcuda.ThresholdType.BINARY))
    res["threshold_otsu_1080p"] = bench(lambda: cvcuda.threshold(t_img[..., :1], scalar_t(0.0), scalar_t(255.0), cvcuda.ThresholdType.OTSU | cvcuda.ThresholdType.BINARY))
    res["histogram_1080p"] = bench(lambda: cvcuda.histogram(t_img[..., :1]))
    res["convertto_u8_f32_1080p"] = bench(lambda: cvcuda.convertto(t_img, nvcv.Type.F32))

    print(json.dumps(res, indent=2))
    print(f"# pixels per call: {mpix:.2f} MPix; throughput MPix/s:")
    for k, v in res.items():
        print(f"#   {k}: {mpix / (v / 1e3):.1f} MPix/s" if v > 0 else f"#   {k}: n/a")
    with open(args.out, "w") as f:
        json.dump({"resolution": f"{W}x{H}", "median_ms": res,
                   "conditions": {"gpu": "Mars GPU", "sdk": "hpcc 3.10.2.6",
                                  "warmup": 3, "iters": 10, "timing": "perf_counter + cuda.synchronize"}},
                  f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
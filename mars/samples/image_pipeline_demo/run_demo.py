"""图像前处理管线 Demo：resize → cvtcolor → threshold(OTSU) → histogram。

CV-CUDA 典型云端成像管线形态：GPU 上完成缩放/色彩转换/二值化/统计，
全程无 host 回读（数据面 __cuda_array_interface__ 互通）。

运行（真机）:
  export HPCC_PATH=/opt/hpcc CUDA_VISIBLE_DEVICES=<空闲卡>
  python run_demo.py            # 读 data/input.npy（无则确定性生成），结果写 result/
"""
import json
import os

import numpy as np
import torch

import cvcuda
import nvcv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULT = os.path.join(HERE, "result")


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


def to_cpu(t):
    ca = t.cuda()
    b = _Buf()
    b.obj = ca
    b.__cuda_array_interface__ = ca.__cuda_array_interface__
    return torch.as_tensor(b).cpu().numpy()


def make_input():
    """确定性合成输入：渐变背景 + 几何形状 + 噪声（BGR U8 256x256）。"""
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[0:256, 0:256]
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[..., 0] = (xx * 255 // 255).astype(np.uint8)          # B: 横向渐变
    img[..., 1] = (yy * 255 // 255).astype(np.uint8)          # G: 纵向渐变
    img[64:192, 64:192, 2] = 255                               # R: 中心方块
    img[100:156, 100:156] = img[100:156, 100:156] // 2         # 内块减亮
    noise = rng.integers(0, 24, (256, 256, 1)).astype(np.uint8)
    img = np.clip(img.astype(np.int32) + noise, 0, 255).astype(np.uint8)
    return img


def main():
    os.makedirs(RESULT, exist_ok=True)
    inp_path = os.path.join(DATA, "input.npy")
    if os.path.exists(inp_path):
        img = np.load(inp_path)
        src = "data/input.npy"
    else:
        img = make_input()
        os.makedirs(DATA, exist_ok=True)
        np.save(inp_path, img)
        src = "generated (deterministic seed 2026)"

    t = gpu(img, "HWC")

    # 1) resize：256x256 -> 128x128（LINEAR）
    r = cvcuda.resize(t, (128, 128, 3), cvcuda.Interp.LINEAR)
    # 2) cvtcolor：BGR -> GRAY
    g = cvcuda.cvtcolor(r, cvcuda.ColorConversion.BGR2GRAY)
    # 3) threshold：OTSU 自动阈值二值化（warp 敏感算子）
    th = gpu(np.zeros((1,), np.float64), "N")
    mv = gpu(np.full((1,), 255.0, np.float64), "N")
    b = cvcuda.threshold(g, th, mv, cvcuda.ThresholdType.OTSU | cvcuda.ThresholdType.BINARY)
    # 4) histogram：二值图统计
    h = cvcuda.histogram(b)

    out_gray = to_cpu(g)[..., 0]
    out_bin = to_cpu(b)[..., 0]
    hist = to_cpu(h).ravel()

    summary = {
        "input": {"source": src, "shape": list(img.shape), "dtype": str(img.dtype)},
        "pipeline": [
            {"op": "resize", "to": [128, 128, 3], "interp": "LINEAR"},
            {"op": "cvtcolor", "code": "BGR2GRAY"},
            {"op": "threshold", "type": "OTSU|BINARY"},
            {"op": "histogram", "bins": int(hist.size)},
        ],
        "outputs": {
            "gray": {"shape": list(out_gray.shape), "min": int(out_gray.min()),
                     "max": int(out_gray.max()), "mean": float(out_gray.mean())},
            "binary": {"shape": list(out_bin.shape), "unique": sorted(set(out_bin.ravel().tolist())),
                       "fg_pixels": int((out_bin > 0).sum())},
            "histogram_nonzero_bins": int((hist > 0).sum()),
        },
    }
    np.save(os.path.join(RESULT, "gray.npy"), out_gray)
    np.save(os.path.join(RESULT, "binary.npy"), out_bin)
    with open(os.path.join(RESULT, "result.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"results written to {RESULT}/")


if __name__ == "__main__":
    main()
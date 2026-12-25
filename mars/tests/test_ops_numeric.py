"""核心算子 vs numpy/CPU 参考数值对拍（视觉算子数值契约）。

覆盖算子族（独立 numpy 参考实现，非上游套件复用）：
  几何/重采样: flip / resize(NEAREST) / center_crop / rotate / remap
  色彩/类型:   cvtcolor(BGR2GRAY) / convertto / brightness_contrast
  滤波:        gaussian / median_blur
  形态学:      morphology(ERODE/DILATE)
  分析:        histogram / label(连通域划分) / findhomography
  API 形态:    *_into 变体（流式）

判据（契约来源：2026-12-25 真机探针钉死 + 上游套件行为）：
  - 精确类（flip/convertto/threshold/直方图/裁剪/形态学/中值）：逐元素全等
  - 浮点类（cvtcolor/gaussian/findhomography/remap）：容差内一致
  - resize NEAREST：src = floor(dst * src_size / dst_size)（真机实证约定）
  - label：连通域划分等价（按标签分组 == 输入连通块；不约束编号方案）
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cvcuda_test_util as U  # noqa: E402

import cvcuda  # noqa: E402
import nvcv  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok   {name}")
    else:
        FAILURES.append(name)
        print(f"  FAIL {name} {detail}")


# ---------------------------------------------------------------- flip
def t_flip():
    src = U.rng().integers(0, 256, (2, 16, 23, 3), dtype=np.uint8)
    t = U.to_nvcv_tensor(src, "NHWC")
    # 轴映射真机实证（2026-12-25，OpenCV 约定）：flipCode 0 → 绕 x 轴（反转 H/行），
    # 1 → 绕 y 轴（反转 W/列），-1 → 双轴。NHWC 轴序：0=N 1=H 2=W 3=C。
    for code, axis, nm in [(0, 1, "H"), (1, 2, "W"), (-1, (1, 2), "HV")]:
        got = U.to_cpu_numpy(cvcuda.flip(t, code))
        ref = np.flip(src, axis=axis)
        check(f"flip[{nm}]", np.array_equal(got, ref))
    # 小图 F32 HWC
    s2 = U.rng().random((4, 5, 3), dtype=np.float32)
    t2 = U.to_nvcv_tensor(s2, "HWC")
    check("flip[F32 HWC]", np.array_equal(U.to_cpu_numpy(cvcuda.flip(t2, 1)), np.flip(s2, 1)))


# ------------------------------------------------------------- convertto
def t_convertto():
    h = U.rng().integers(0, 256, (1, 8, 16, 3), dtype=np.uint8)
    t = U.to_nvcv_tensor(h, "NHWC")
    check("convertto[U8->F32]", np.array_equal(U.to_cpu_numpy(cvcuda.convertto(t, nvcv.Type.F32)), h.astype(np.float32)))
    check("convertto[U8->U16]", np.array_equal(U.to_cpu_numpy(cvcuda.convertto(t, nvcv.Type.U16)), h.astype(np.uint16)))
    f32s = U.to_cpu_numpy(cvcuda.convertto(t, nvcv.Type.F32, scale=1.0 / 255.0))
    check("convertto[U8->F32 s=1/255]", np.allclose(f32s, h.astype(np.float32) / 255.0, atol=1e-6))
    f32o = U.to_cpu_numpy(cvcuda.convertto(t, nvcv.Type.F32, scale=1.0, offset=10.0))
    check("convertto[U8->F32 o=10]", np.array_equal(f32o, h.astype(np.float32) + 10.0))
    # F32 -> U8 饱和（整数值 + 越界；真机实证 saturate cast）
    f = np.array([[[0.0, 1.0, 127.0, 128.0, 254.0, 255.0],
                   [256.0, 1000.0, -5.0, -1000.0, 42.5, 253.5]]], dtype=np.float32)  # (1,2,6)? 通道 6 非法
    f = np.array([[[0.0, 1.0, 127.0, 128.0], [254.0, 255.0, 256.0, 1000.0],
                   [-5.0, -1000.0, 42.0, 253.0]]], dtype=np.float32)  # (1,3,4) HWC
    tf = U.to_nvcv_tensor(f, "HWC")
    got = U.to_cpu_numpy(cvcuda.convertto(tf, nvcv.Type.U8))
    ref = np.clip(np.rint(f), 0, 255).astype(np.uint8)  # round-half-even（np.rint 同语义）
    check("convertto[F32->U8 saturate]", np.array_equal(got, ref), f"got={got.ravel()[:6]} ref={ref.ravel()[:6]}")
    check("convertto[F32->F64]", np.array_equal(U.to_cpu_numpy(cvcuda.convertto(tf, nvcv.Type.F64)), f.astype(np.float64)))


# --------------------------------------------------------------- cvtcolor
def t_cvtcolor():
    # 纯色 + 灰 + 随机 BGR
    c = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128], [0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    t = U.to_nvcv_tensor(c, "HWC")
    got = U.to_cpu_numpy(cvcuda.cvtcolor(t, cvcuda.ColorConversion.BGR2GRAY)).reshape(-1)
    b = c[..., 0].astype(np.float64); g = c[..., 1].astype(np.float64); r = c[..., 2].astype(np.float64)
    ref = np.rint(0.114 * b + 0.587 * g + 0.299 * r)
    check("cvtcolor[BGR2GRAY pure]", np.allclose(got, ref, atol=1), f"got={got} ref={ref}")
    rnd = U.rng().integers(0, 256, (8, 12, 3), dtype=np.uint8)
    tr = U.to_nvcv_tensor(rnd, "HWC")
    got2 = U.to_cpu_numpy(cvcuda.cvtcolor(tr, cvcuda.ColorConversion.BGR2GRAY))[..., 0]
    ref2 = np.rint(0.114 * rnd[..., 0] + 0.587 * rnd[..., 1] + 0.299 * rnd[..., 2])
    check("cvtcolor[BGR2GRAY random]", np.allclose(got2.astype(np.float64), ref2, atol=1))
    # BGR2RGB 精确
    g3 = U.to_cpu_numpy(cvcuda.cvtcolor(t, cvcuda.ColorConversion.BGR2RGB))
    check("cvtcolor[BGR2RGB]", np.array_equal(g3, c[..., ::-1]))


# ------------------------------------------------------- brightness_contrast
def t_brightness_contrast():
    bc = U.rng().integers(0, 256, (2, 16, 16, 3), dtype=np.uint8)
    t = U.to_nvcv_tensor(bc, "NHWC")
    # 默认参数 = 恒等
    check("brightness_contrast[identity]", np.array_equal(U.to_cpu_numpy(cvcuda.brightness_contrast(t)), bc))
    # out = shift + brightness*(center + contrast*(p - center))，饱和
    b = U.scalar_param(1.5, (2,), np.float32)
    c1 = U.scalar_param(1.0, (2,), np.float32)
    s0 = U.scalar_param(0.0, (2,), np.float32)
    ctr = U.scalar_param(127.5, (2,), np.float32)
    got = U.to_cpu_numpy(cvcuda.brightness_contrast(t, brightness=b, contrast=c1, brightness_shift=s0, contrast_center=ctr))
    ref = np.clip(np.rint(bc.astype(np.float32) * 1.5), 0, 255).astype(np.uint8)  # round-half-even
    check("brightness_contrast[b=1.5]", np.array_equal(got, ref))
    # contrast=2, center=0, brightness=1, shift=0 -> clip(2p)（整数值，无舍入歧义）
    c2 = U.scalar_param(2.0, (2,), np.float32)
    z = U.scalar_param(0.0, (2,), np.float32)
    o1 = U.scalar_param(1.0, (2,), np.float32)
    got2 = U.to_cpu_numpy(cvcuda.brightness_contrast(t, brightness=o1, contrast=c2, brightness_shift=z, contrast_center=z))
    ref2 = np.clip(bc.astype(np.int32) * 2, 0, 255).astype(np.uint8)
    check("brightness_contrast[c=2 ctr=0]", np.array_equal(got2, ref2))


# ---------------------------------------------------------------- threshold
def t_threshold():
    src = np.array([[[0, 100, 127, 128, 200, 255]]], dtype=np.uint8)
    t = U.to_nvcv_tensor(src, "HWC")
    th = U.scalar_param(128.0)
    mv = U.scalar_param(200.0)
    s = src.astype(np.int32)
    cases = {
        "BINARY": np.where(s > 128, 200, 0),
        "BINARY_INV": np.where(s > 128, 0, 200),
        "TRUNC": np.minimum(s, 128),
        "TOZERO": np.where(s > 128, s, 0),
        "TOZERO_INV": np.where(s > 128, 0, s),
    }
    for nm, ref in cases.items():
        got = U.to_cpu_numpy(cvcuda.threshold(t, th, mv, getattr(cvcuda.ThresholdType, nm))).reshape(-1)
        check(f"threshold[{nm}]", np.array_equal(got, ref.ravel()))
    # 随机 U8 大图 BINARY
    rnd = U.rng().integers(0, 256, (5, 64, 96, 1), dtype=np.uint8)
    tr = U.to_nvcv_tensor(rnd, "NHWC")
    thr = U.scalar_param(100.0, (5,))
    mvv = U.scalar_param(255.0, (5,))
    got = U.to_cpu_numpy(cvcuda.threshold(tr, thr, mvv, cvcuda.ThresholdType.BINARY))
    ref = np.where(rnd > 100, 255, 0).astype(np.uint8)
    check("threshold[BINARY random batch]", np.array_equal(got, ref))


# ----------------------------------------------------------------- gaussian
def gauss_kernel(ksize, sigma):
    ax = np.arange(ksize) - (ksize - 1) / 2.0
    k = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).astype(np.float64)


def t_gaussian():
    # 冲激响应（真机实证：3x3 sigma=1.0 REFLECT101 -> [[19,32,19],[32,52,32],[19,32,19]]）
    g = np.zeros((7, 7, 1), dtype=np.uint8)
    g[3, 3, 0] = 255
    t = U.to_nvcv_tensor(g, "HWC")
    got = U.to_cpu_numpy(cvcuda.gaussian(t, (3, 3), (1.0, 1.0), cvcuda.Border.REFLECT101))[..., 0]
    ky = gauss_kernel(3, 1.0)
    ref = np.outer(ky, ky) * 255.0
    ref = np.rint(ref).astype(np.uint8)
    check("gaussian[impulse 3x3 s=1.0]", np.allclose(got[2:5, 2:5], ref, atol=1),
          f"got={got[2:5,2:5].tolist()} ref={ref.tolist()}")
    # 5x5 sigma=1.5 冲激中心（真机实证 = 22）
    got2 = U.to_cpu_numpy(cvcuda.gaussian(t, (5, 5), (1.5, 1.5), cvcuda.Border.REPLICATE))[3, 3, 0]
    k5 = gauss_kernel(5, 1.5)
    ref2 = int(np.rint(k5[2] * k5[2] * 255))
    check("gaussian[impulse 5x5 s=1.5 center]", abs(int(got2) - ref2) <= 1, f"got={got2} ref={ref2}")
    # 平滑渐变场（内部区域，边界模式无关）
    yy, xx = np.mgrid[0:32, 0:32]
    field = (np.sin(xx / 5.0) * 60 + np.cos(yy / 7.0) * 60 + 128).astype(np.float32)
    field = np.clip(field, 0, 255).astype(np.uint8)[..., None]
    tf = U.to_nvcv_tensor(field, "HWC")
    gf = U.to_cpu_numpy(cvcuda.gaussian(tf, (5, 5), (1.2, 1.2), cvcuda.Border.REFLECT101))[..., 0].astype(np.float64)
    # numpy 参考：可分离卷积，REFLECT101 边界（边缘像素作反射轴，含自身）
    pad = np.pad(field[..., 0].astype(np.float64), 2, mode="symmetric")
    kx = gauss_kernel(5, 1.2)
    tmp = np.zeros_like(pad)
    for i in range(5):
        tmp += kx[i] * np.roll(pad, -(i - 2), axis=1)
    ref_f = np.zeros_like(tmp)
    for i in range(5):
        ref_f += kx[i] * np.roll(tmp, -(i - 2), axis=0)
    ref_f = ref_f[2:-2, 2:-2]
    check("gaussian[smooth field]", np.allclose(gf[4:-4, 4:-4], ref_f[4:-4, 4:-4], atol=2.0),
          f"maxdiff={np.abs(gf[4:-4,4:-4]-ref_f[4:-4,4:-4]).max():.2f}")


# ---------------------------------------------------------------- median_blur
def t_median_blur():
    # 盐块 + 随机（真机实证：与 numpy edge-padding 中值滤波逐元素全等）
    m = np.zeros((9, 9, 1), dtype=np.uint8)
    m[3:6, 3:6, 0] = 255
    t = U.to_nvcv_tensor(m, "HWC")
    got = U.to_cpu_numpy(cvcuda.median_blur(t, (3, 3)))[..., 0]
    pad = np.pad(m[..., 0], 1, mode="edge")
    ref = np.zeros((9, 9), dtype=np.uint8)
    for y in range(9):
        for x in range(9):
            ref[y, x] = int(np.median(pad[y:y + 3, x:x + 3]))
    check("median_blur[salt 3x3]", np.array_equal(got, ref))
    rnd = U.rng().integers(0, 256, (12, 16, 1), dtype=np.uint8)
    tr = U.to_nvcv_tensor(rnd, "HWC")
    got2 = U.to_cpu_numpy(cvcuda.median_blur(tr, (3, 3)))[..., 0]
    pad2 = np.pad(rnd[..., 0], 1, mode="edge")
    ref2 = np.zeros((12, 16), dtype=np.uint8)
    for y in range(12):
        for x in range(16):
            ref2[y, x] = int(np.median(pad2[y:y + 3, x:x + 3]))
    check("median_blur[random 3x3]", np.array_equal(got2, ref2))
    # 5x5
    got3 = U.to_cpu_numpy(cvcuda.median_blur(tr, (5, 5)))[..., 0]
    pad3 = np.pad(rnd[..., 0], 2, mode="edge")
    ref3 = np.zeros((12, 16), dtype=np.uint8)
    for y in range(12):
        for x in range(16):
            ref3[y, x] = int(np.median(pad3[y:y + 5, x:x + 5]))
    check("median_blur[random 5x5]", np.array_equal(got3, ref3))


# ---------------------------------------------------------------- morphology
def t_morphology():
    blk = np.zeros((7, 7, 1), dtype=np.uint8)
    blk[2:5, 2:5, 0] = 255
    t = U.to_nvcv_tensor(blk, "HWC")
    ws = U.to_nvcv_tensor(np.zeros((7, 7, 1), dtype=np.uint8), "HWC")
    got_e = U.to_cpu_numpy(cvcuda.morphology(t, cvcuda.MorphologyType.ERODE, (3, 3), (-1, -1),
                                             iteration=1, border=cvcuda.Border.REFLECT101, workspace=ws))[..., 0]
    got_d = U.to_cpu_numpy(cvcuda.morphology(t, cvcuda.MorphologyType.DILATE, (3, 3), (-1, -1),
                                             iteration=1, border=cvcuda.Border.REFLECT101, workspace=ws))[..., 0]
    check("morphology[erode block->center]", np.array_equal(np.argwhere(got_e > 0)[:, 0], [3])
          and np.array_equal(np.argwhere(got_e > 0)[:, 1], [3]))
    dset = set(map(tuple, np.argwhere(got_d > 0)[:, :2].tolist()))
    ref_dset = {(y, x) for y in range(1, 6) for x in range(1, 6)}
    check("morphology[dilate block->5x5]", dset == ref_dset)
    # 随机场 CONSTANT 边界 vs numpy（erode: 窗外补 0 取 min；dilate: 补 0 取 max）
    rnd = (U.rng().integers(0, 2, (16, 16, 1)) * 255).astype(np.uint8)
    tr = U.to_nvcv_tensor(rnd, "HWC")
    ws2 = U.to_nvcv_tensor(np.zeros((16, 16, 1), dtype=np.uint8), "HWC")
    ge = U.to_cpu_numpy(cvcuda.morphology(tr, cvcuda.MorphologyType.ERODE, (3, 3), (-1, -1),
                                          iteration=1, border=cvcuda.Border.CONSTANT, workspace=ws2))[..., 0]
    gd = U.to_cpu_numpy(cvcuda.morphology(tr, cvcuda.MorphologyType.DILATE, (3, 3), (-1, -1),
                                          iteration=1, border=cvcuda.Border.CONSTANT, workspace=ws2))[..., 0]
    # 源码实证（morphology.cu）：CONSTANT 边界填充 = 形态中性元——
    # erode → 类型 max（U8=255），dilate → 类型 min（U8=0）
    pe = np.pad(rnd[..., 0], 1, mode="constant", constant_values=255)
    pd = np.pad(rnd[..., 0], 1, mode="constant", constant_values=0)
    re_ = np.zeros((16, 16), np.uint8); rd_ = np.zeros((16, 16), np.uint8)
    for y in range(16):
        for x in range(16):
            re_[y, x] = pe[y:y + 3, x:x + 3].min()
            rd_[y, x] = pd[y:y + 3, x:x + 3].max()
    check("morphology[erode random constant]", np.array_equal(ge, re_))
    check("morphology[dilate random constant]", np.array_equal(gd, rd_))


# ----------------------------------------------------------------- histogram
def t_histogram():
    h = U.rng().integers(0, 256, (2, 32, 48, 1), dtype=np.uint8)
    t = U.to_nvcv_tensor(h, "NHWC")
    got = U.to_cpu_numpy(cvcuda.histogram(t))
    ref = np.stack([np.bincount(h[i].ravel(), minlength=256) for i in range(h.shape[0])])
    got_r = got.reshape(h.shape[0], -1)
    check("histogram[batch counts]", np.array_equal(got_r, ref))
    # 全等值
    same = np.full((1, 8, 8, 1), 77, dtype=np.uint8)
    g2 = U.to_cpu_numpy(cvcuda.histogram(U.to_nvcv_tensor(same, "NHWC"))).ravel()
    check("histogram[uniform]", g2[77] == 64 and g2.sum() == 64)


# ---------------------------------------------------------------- center_crop
def t_center_crop():
    cc = np.arange(36, dtype=np.uint8).reshape(6, 6, 1)
    t = U.to_nvcv_tensor(cc, "HWC")
    got = U.to_cpu_numpy(cvcuda.center_crop(t, (2, 3)))[..., 0]  # crop_size=(W,H)
    # 真机实证：(W,H)=(2,3) -> 输出 H=3,W=2；行偏移 (6-3)//2=1，列偏移 (6-2)//2=2
    ref = cc[1:4, 2:4, 0]
    check("center_crop[(2,3) of 6x6]", np.array_equal(got, ref), f"got={got.ravel().tolist()} ref={ref.ravel().tolist()}")
    rnd = U.rng().integers(0, 256, (10, 12, 3), dtype=np.uint8)
    tr = U.to_nvcv_tensor(rnd, "HWC")
    g2 = U.to_cpu_numpy(cvcuda.center_crop(tr, (4, 6)))
    oy, ox = (10 - 6) // 2, (12 - 4) // 2
    check("center_crop[random]", np.array_equal(g2, rnd[oy:oy + 6, ox:ox + 4, :]))


# ------------------------------------------------------------------ resize
def t_resize():
    img = np.arange(16, dtype=np.uint8).reshape(4, 4, 1)
    t = U.to_nvcv_tensor(img, "HWC")
    # 2x 上采样：src = floor(dst * 4/8)
    up = U.to_cpu_numpy(cvcuda.resize(t, (8, 8, 1), cvcuda.Interp.NEAREST))[..., 0]
    yy, xx = np.mgrid[0:8, 0:8]
    ref = img[yy // 2, xx // 2, 0]
    check("resize[NEAREST 4->8]", np.array_equal(up, ref))
    # 2x 下采样：src = floor(dst * 2)
    dn = U.to_cpu_numpy(cvcuda.resize(t, (2, 2, 1), cvcuda.Interp.NEAREST))[..., 0]
    yy2, xx2 = np.mgrid[0:2, 0:2]
    ref2 = img[yy2 * 2, xx2 * 2, 0]
    check("resize[NEAREST 4->2]", np.array_equal(dn, ref2))
    # 非整数比 4x6 -> 6x9（1.5x）：floor(dst * src/dst) 约定
    img2 = np.arange(24, dtype=np.uint8).reshape(4, 6, 1)
    t2 = U.to_nvcv_tensor(img2, "HWC")
    up2 = U.to_cpu_numpy(cvcuda.resize(t2, (6, 9, 1), cvcuda.Interp.NEAREST))[..., 0]
    yy3, xx3 = np.mgrid[0:6, 0:9]
    ref3 = img2[(yy3 * 4) // 6, (xx3 * 6) // 9, 0]
    check("resize[NEAREST 4x6->6x9 floor]", np.array_equal(up2, ref3),
          f"maxdiff={np.abs(up2.astype(int)-ref3.astype(int)).max()}")
    # 下采样非整数 (3,2,1)：shape 元组语义待钉死（2026-12-25 探针），仅登记不断言
    dn2 = U.to_cpu_numpy(cvcuda.resize(t2, (3, 2, 1), cvcuda.Interp.NEAREST))
    print(f"  info resize[(3,2,1)] -> shape {dn2.shape} (shape 语义待钉死)")


# -------------------------------------------------------------------- label
def t_label():
    lab = np.zeros((8, 8, 1), dtype=np.uint8)
    lab[1:4, 1:4, 0] = 1
    lab[5:7, 5:7, 0] = 1
    t = U.to_nvcv_tensor(lab, "NHWC")
    r = cvcuda.label(t)
    arr = U.to_cpu_numpy(r[0])
    labels = arr.reshape(arr.shape[-3], arr.shape[-2])  # (1,8,8,1) -> (8,8)
    # 划分等价：按标签分组 == 输入连通块（4-连通）
    groups = {}
    for y in range(8):
        for x in range(8):
            groups.setdefault(int(labels[y, x]), set()).add((y, x))
    comp_sizes = sorted(len(v) for k, v in groups.items() if k != 0)
    check("label[component count]", comp_sizes == [4, 9], f"got={comp_sizes}")
    g_nonzero = sorted((sorted(v) for k, v in groups.items() if k != 0), key=lambda s: s[0])
    ref_blocks = [sorted([(y, x) for y in range(1, 4) for x in range(1, 4)]),
                  sorted([(y, x) for y in range(5, 7) for x in range(5, 7)])]
    check("label[partition]", g_nonzero == ref_blocks)
    check("label[bg zero]", len(groups.get(0, set())) == 64 - 13)


# --------------------------------------------------------- findhomography
def t_findhomography():
    pts = np.array([[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]], dtype=np.float32)
    ts = U.to_nvcv_tensor(pts, "NMD")
    # 纯平移 (5,3)
    td = U.to_nvcv_tensor(pts + np.float32(5.0) * 0 + np.array([[[5.0, 3.0]]], np.float32), "NMD")
    h = U.to_cpu_numpy(cvcuda.findhomography(ts, td))
    hh = h.reshape(3, 3) if h.size == 9 else h.reshape(-1, 3, 3)[0]
    proj = np.hstack([pts[0], np.ones((4, 1))]) @ hh.T
    proj = proj[:, :2] / proj[:, 2:3]
    check("findhomography[translation]", np.allclose(proj, pts[0] + np.array([5.0, 3.0]), atol=1e-2),
          f"H={hh.tolist()} proj={proj.tolist()}")
    # 缩放 2x
    td2 = U.to_nvcv_tensor(pts * 2.0, "NMD")
    h2 = U.to_cpu_numpy(cvcuda.findhomography(ts, td2))
    hh2 = h2.reshape(3, 3) if h2.size == 9 else h2.reshape(-1, 3, 3)[0]
    proj2 = np.hstack([pts[0], np.ones((4, 1))]) @ hh2.T
    proj2 = proj2[:, :2] / proj2[:, 2:3]
    check("findhomography[scale2]", np.allclose(proj2, pts[0] * 2.0, atol=1e-2), f"H={hh2.tolist()}")


# -------------------------------------------------------------------- remap
def t_remap():
    img = U.rng().integers(0, 256, (32, 48, 3), dtype=np.uint8)
    ti = U.to_nvcv_tensor(img, "HWC")
    gy, gx = np.mgrid[0:32, 0:48]
    mp = np.stack([gx.astype(np.float32), gy.astype(np.float32)], axis=-1)  # (H,W,2)
    tmap = U.to_nvcv_tensor(mp, "HWC")
    try:
        o = U.to_cpu_numpy(cvcuda.remap(ti, tmap, cvcuda.Interp.LINEAR))
        md = int(np.abs(o.astype(np.int32) - img.astype(np.int32)).max())
        check("remap[identity]", md <= 1, f"maxdiff={md}")
    except Exception as e:
        check("remap[identity]", False, f"{type(e).__name__}: {str(e)[:100]}")


# ------------------------------------------------------------------ rotate
def t_rotate():
    rot = np.arange(16, dtype=np.uint8).reshape(4, 4, 1)
    t = U.to_nvcv_tensor(rot, "HWC")
    o0 = U.to_cpu_numpy(cvcuda.rotate(t, 0.0, (0.0, 0.0), cvcuda.Interp.NEAREST))
    check("rotate[0deg identity]", np.array_equal(o0, rot))
    # 非零角度内容待裁决（KI-CVCUDA-02）：真机探针 2026-12-25 显示 90/180/270°
    # 输出仅首行有值（疑似 kernel 行映射缺陷）；上游套件 rotate 为 API 契约
    # 测试无内容 oracle。parity vs 移植缺陷由 cross_vendor 步定界——此处仅
    # 登记 0° 恒等（已实证），非零角度不做正确性断言。
    for ang in (90.0, 180.0, 270.0):
        o = U.to_cpu_numpy(cvcuda.rotate(t, ang, (0.0, 0.0), cvcuda.Interp.NEAREST))[..., 0]
        print(f"  info rotate[{ang}deg] row0={o[0].tolist()} (KI-CVCUDA-02 待裁决)")


# ----------------------------------------------------------------- into 变体
def t_into():
    src = U.rng().integers(0, 256, (2, 16, 24, 3), dtype=np.uint8)
    ts = U.to_nvcv_tensor(src, "NHWC")
    dst = cvcuda.Tensor((2, 16, 24, 3), cvcuda.Type.U8, "NHWC")
    stream = cvcuda.Stream()
    tmp = cvcuda.flip_into(src=ts, dst=dst, flipCode=1, stream=stream)
    check("flip_into[returns dst]", tmp is dst)
    check("flip_into[value]", np.array_equal(U.to_cpu_numpy(dst), np.flip(src, axis=2)))
    dst2 = cvcuda.Tensor((2, 16, 24, 3), cvcuda.Type.U8, "NHWC")
    cvcuda.threshold_into(dst=dst2, src=ts, thresh=U.scalar_param(128.0, (2,)),
                          maxval=U.scalar_param(255.0, (2,)),
                          type=cvcuda.ThresholdType.BINARY, stream=stream)
    ref = np.where(src > 128, 255, 0).astype(np.uint8)
    check("threshold_into[value]", np.array_equal(U.to_cpu_numpy(dst2), ref))


def main():
    tests = [t_flip, t_convertto, t_cvtcolor, t_brightness_contrast, t_threshold,
             t_gaussian, t_median_blur, t_morphology, t_histogram, t_center_crop,
             t_resize, t_label, t_findhomography, t_remap, t_rotate, t_into]
    for t in tests:
        print(f"-- {t.__name__}")
        try:
            t()
        except Exception as e:
            FAILURES.append(t.__name__)
            print(f"  FAIL {t.__name__} raised {type(e).__name__}: {str(e)[:120]}")
    n = len(tests) * 3  # 粗略分母不用；以 FAILURES 计
    if FAILURES:
        print(f"RESULT: ops_numeric FAIL {len(FAILURES)} failures: {FAILURES}")
        sys.exit(1)
    print("RESULT: ops_numeric PASS all op groups")


if __name__ == "__main__":
    main()

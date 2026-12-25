"""逐算子确定性 dump（移植 vs 厂商参考交叉对拍用）。

同一固定种子输入、同一算子调用，在移植 wheel 与厂商参考 wheel 各跑一遍，
输出存 npz；compare 侧逐算子对比（契约级，SDK 代不同非位级 oracle）。

用法: python dump_ops.py <output.npz> [--tag ours|vendor]
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cvcuda_test_util as U  # noqa: E402

import cvcuda  # noqa: E402
import nvcv  # noqa: E402


def build_inputs():
    rng = np.random.default_rng(42)
    inp = {}
    inp["img_u8_nhwc"] = rng.integers(0, 256, (2, 32, 48, 3), dtype=np.uint8)
    inp["img_u8_hwc"] = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    inp["img_u16"] = rng.integers(0, 65536, (16, 16, 1), dtype=np.uint16)
    inp["img_f32"] = rng.random((16, 16, 3), dtype=np.float32)
    inp["ramp4x4"] = np.arange(16, dtype=np.uint8).reshape(4, 4, 1)
    inp["ramp4x6"] = np.arange(24, dtype=np.uint8).reshape(4, 6, 1)
    inp["bgr_pure"] = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]], dtype=np.uint8)
    inp["salt"] = np.zeros((9, 9, 1), dtype=np.uint8)
    inp["salt"][3:6, 3:6, 0] = 255
    inp["blk7"] = np.zeros((7, 7, 1), dtype=np.uint8)
    inp["blk7"][2:5, 2:5, 0] = 255
    inp["thresh_src"] = np.array([[[0, 100, 127, 128, 200, 255]]], dtype=np.uint8)
    bim = np.concatenate([rng.integers(30, 70, 3000), rng.integers(160, 220, 3000)]).astype(np.uint8)
    inp["bimodal"] = bim.reshape(60, 100, 1)
    inp["hist_src"] = rng.integers(0, 256, (2, 32, 48, 1), dtype=np.uint8)
    inp["cc6"] = np.arange(36, dtype=np.uint8).reshape(6, 6, 1)
    inp["rot4"] = np.arange(16, dtype=np.uint8).reshape(4, 4, 1)
    inp["lab8"] = np.zeros((8, 8, 1), dtype=np.uint8)
    inp["lab8"][1:4, 1:4, 0] = 1
    inp["lab8"][5:7, 5:7, 0] = 1
    pts = np.array([[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]], dtype=np.float32)
    inp["homo_src"] = pts
    inp["homo_dst_tr"] = pts + np.array([[[5.0, 3.0]]], np.float32)
    inp["homo_dst_sc"] = pts * 2.0
    inp["bc_src"] = rng.integers(0, 256, (2, 16, 16, 3), dtype=np.uint8)
    inp["gauss_imp"] = np.zeros((7, 7, 1), dtype=np.uint8)
    inp["gauss_imp"][3, 3, 0] = 255
    inp["f32_src"] = rng.integers(0, 256, (1, 8, 8, 3), dtype=np.uint8).astype(np.float32)
    return inp


def run_all():
    inp = build_inputs()
    out = {}

    def t(key, layout):
        return U.to_nvcv_tensor(inp[key], layout)

    def put(name, nvcv_t):
        out[name] = U.to_cpu_numpy(nvcv_t)

    # flip
    put("flip_h", cvcuda.flip(t("img_u8_nhwc", "NHWC"), 0))
    put("flip_v", cvcuda.flip(t("img_u8_nhwc", "NHWC"), 1))
    put("flip_hv", cvcuda.flip(t("img_u8_nhwc", "NHWC"), -1))
    # convertto
    put("cto_u8_f32", cvcuda.convertto(t("img_u8_nhwc", "NHWC"), nvcv.Type.F32))
    put("cto_u8_u16", cvcuda.convertto(t("img_u8_nhwc", "NHWC"), nvcv.Type.U16))
    put("cto_f32_u8", cvcuda.convertto(t("f32_src", "NHWC"), nvcv.Type.U8))
    # cvtcolor
    put("cvt_bgr2gray", cvcuda.cvtcolor(t("bgr_pure", "HWC"), cvcuda.ColorConversion.BGR2GRAY))
    put("cvt_bgr2rgb", cvcuda.cvtcolor(t("bgr_pure", "HWC"), cvcuda.ColorConversion.BGR2RGB))
    put("cvt_bgr2hsv", cvcuda.cvtcolor(t("bgr_pure", "HWC"), cvcuda.ColorConversion.BGR2HSV))
    # brightness_contrast
    bc = t("bc_src", "NHWC")
    put("bc_identity", cvcuda.brightness_contrast(bc))
    put("bc_b15", cvcuda.brightness_contrast(
        bc, brightness=U.scalar_param(1.5, (2,), np.float32), contrast=U.scalar_param(1.0, (2,), np.float32),
        brightness_shift=U.scalar_param(0.0, (2,), np.float32), contrast_center=U.scalar_param(127.5, (2,), np.float32)))
    # threshold
    ts = t("thresh_src", "HWC")
    th128, mv200 = U.scalar_param(128.0), U.scalar_param(200.0)
    for nm, tt in [("binary", cvcuda.ThresholdType.BINARY), ("binary_inv", cvcuda.ThresholdType.BINARY_INV),
                   ("trunc", cvcuda.ThresholdType.TRUNC), ("tozero", cvcuda.ThresholdType.TOZERO),
                   ("tozero_inv", cvcuda.ThresholdType.TOZERO_INV)]:
        put(f"thresh_{nm}", cvcuda.threshold(ts, th128, mv200, tt))
    tb = t("bimodal", "NHWC")
    put("thresh_otsu", cvcuda.threshold(tb, U.scalar_param(0.0), U.scalar_param(255.0),
                                         cvcuda.ThresholdType.OTSU | cvcuda.ThresholdType.BINARY))
    # resize
    r4 = t("ramp4x4", "HWC")
    put("resize_nearest_up", cvcuda.resize(r4, (8, 8, 1), cvcuda.Interp.NEAREST))
    put("resize_nearest_dn", cvcuda.resize(r4, (2, 2, 1), cvcuda.Interp.NEAREST))
    put("resize_linear_up", cvcuda.resize(r4, (8, 8, 1), cvcuda.Interp.LINEAR))
    put("resize_linear_dn", cvcuda.resize(r4, (2, 2, 1), cvcuda.Interp.LINEAR))
    r46 = t("ramp4x6", "HWC")
    put("resize_nearest_15x", cvcuda.resize(r46, (6, 9, 1), cvcuda.Interp.NEAREST))
    # gaussian / median
    gi = t("gauss_imp", "HWC")
    put("gauss_3x3_s1", cvcuda.gaussian(gi, (3, 3), (1.0, 1.0), cvcuda.Border.REFLECT101))
    put("gauss_5x5_s15", cvcuda.gaussian(gi, (5, 5), (1.5, 1.5), cvcuda.Border.REPLICATE))
    salt = t("salt", "HWC")
    put("median_3x3", cvcuda.median_blur(salt, (3, 3)))
    # morphology
    blk = t("blk7", "HWC")
    ws = t("blk7", "HWC")
    put("morph_erode", cvcuda.morphology(blk, cvcuda.MorphologyType.ERODE, (3, 3), (-1, -1),
                                         iteration=1, border=cvcuda.Border.REFLECT101, workspace=ws))
    put("morph_dilate", cvcuda.morphology(blk, cvcuda.MorphologyType.DILATE, (3, 3), (-1, -1),
                                          iteration=1, border=cvcuda.Border.REFLECT101, workspace=ws))
    # histogram
    put("histogram", cvcuda.histogram(t("hist_src", "NHWC")))
    # center_crop
    put("center_crop", cvcuda.center_crop(t("cc6", "HWC"), (2, 3)))
    # rotate
    r4t = t("rot4", "HWC")
    put("rotate_0", cvcuda.rotate(r4t, 0.0, (0.0, 0.0), cvcuda.Interp.NEAREST))
    put("rotate_90", cvcuda.rotate(r4t, 90.0, (0.0, 0.0), cvcuda.Interp.NEAREST))
    put("rotate_180", cvcuda.rotate(r4t, 180.0, (0.0, 0.0), cvcuda.Interp.NEAREST))
    # label
    put("label", cvcuda.label(t("lab8", "NHWC"))[0])
    # findhomography
    put("homog_tr", cvcuda.findhomography(t("homo_src", "NMD"), t("homo_dst_tr", "NMD")))
    put("homog_sc", cvcuda.findhomography(t("homo_src", "NMD"), t("homo_dst_sc", "NMD")))
    # u16 / f32 数据面
    put("flip_u16", cvcuda.flip(t("img_u16", "HWC"), 1))
    put("flip_f32", cvcuda.flip(t("img_f32", "HWC"), 0))
    return out


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "dump.npz"
    data = run_all()
    np.savez(out_path, **{k: np.asarray(v) for k, v in data.items()})
    print(f"dumped {len(data)} ops -> {out_path}")


if __name__ == "__main__":
    main()
"""API 面回归：公开 API 计数与厂商参考包完全一致（2026-12 基线）。

判据（与厂商参考包对拍基线，AGENTS.md §6）：
  - cvcuda 公开 API（dir 非下划线）= 233
  - nvcv   公开 API = 92
  - cvcuda `*_into` 变体 = 53
另抽查核心算子名在位。任一计数漂移即 FAIL（API 面回归门禁）。
"""
import sys

EXPECTED = {"cvcuda": 233, "nvcv": 92, "into": 53}

REQUIRED_OPS = [
    # 上游紧凑命名（2026-12-25 树级核实，53 算子面全量）
    "adaptivethreshold", "advcvtcolor", "averageblur", "bilateral_filter",
    "bndbox", "boxblur", "brightness_contrast", "center_crop",
    "channelreorder", "color_twist", "composite", "conv2d", "convertto",
    "copymakeborder", "copymakeborderstack", "crop_flip_normalize_reformat",
    "customcrop", "cvtcolor", "erase", "findhomography", "flip",
    "gamma_contrast", "gaussian", "gaussiannoise", "histogram",
    "histogrameq", "hq_resize", "inpaint", "joint_bilateral_filter",
    "label", "laplacian", "match", "max_loc", "median_blur", "min_loc",
    "min_max_loc", "minarearect", "morphology", "nms", "normalize", "osd",
    "padandstack", "pillowresize", "random_resized_crop", "reformat",
    "remap", "resize", "rotate", "sift", "stack", "threshold",
    "warp_affine", "warp_perspective",
]


def main():
    import cvcuda
    import nvcv

    cv = [n for n in dir(cvcuda) if not n.startswith("_")]
    nv = [n for n in dir(nvcv) if not n.startswith("_")]
    into = [n for n in cv if n.endswith("_into")]

    missing = [op for op in REQUIRED_OPS if op not in cv and op + "_into" not in cv]
    detail = (f"cvcuda={len(cv)}/{EXPECTED['cvcuda']} nvcv={len(nv)}/{EXPECTED['nvcv']} "
              f"into={len(into)}/{EXPECTED['into']} missing_ops={len(missing)}")

    ok = (len(cv) == EXPECTED["cvcuda"] and len(nv) == EXPECTED["nvcv"]
          and len(into) == EXPECTED["into"] and not missing)
    if not ok:
        if missing:
            detail += f" {missing[:8]}"
        print(f"RESULT: api_surface FAIL {detail}")
        sys.exit(1)
    print(f"RESULT: api_surface PASS {detail}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        print(f"RESULT: api_surface FAIL {type(e).__name__}: {e}")
        sys.exit(1)
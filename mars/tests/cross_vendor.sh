#!/usr/bin/env bash
# 移植 vs 厂商参考交叉对拍：两 venv 各跑 dump_ops.py，逐算子对比。
# 用法: bash cross_vendor.sh <ours_python> <vendor_python> <logdir>
# 退出码: 0 = 全部算子对拍一致（含容差）；1 = 存在差异；42 = SKIP（RESULT: 行标记）
set -u
OURS_PY="$1"; VENDOR_PY="$2"; LOGDIR="$3"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

D_OURS="$LOGDIR/dump-ours.npz"
D_VEND="$LOGDIR/dump-vendor.npz"

"$OURS_PY" "$HERE/dump_ops.py" "$D_OURS" >"$LOGDIR/cross-ours.log" 2>&1 || {
  echo "RESULT: cross_vendor FAIL ours dump failed"; tail -3 "$LOGDIR/cross-ours.log"; exit 1; }
"$VENDOR_PY" "$HERE/dump_ops.py" "$D_VEND" >"$LOGDIR/cross-vendor.log" 2>&1 || {
  echo "RESULT: cross_vendor FAIL vendor dump failed"; tail -3 "$LOGDIR/cross-vendor.log"; exit 1; }

"$OURS_PY" - "$D_OURS" "$D_VEND" <<'EOF'
import sys
import numpy as np

a = np.load(sys.argv[1])
b = np.load(sys.argv[2])
keys = sorted(set(a.files) | set(b.files))
# 整数/精确类算子：全等；浮点类：容差
EXACT = {"flip_h", "flip_v", "flip_hv", "flip_u16", "flip_f32", "cto_u8_f32", "cto_u8_u16",
         "cto_f32_u8", "cvt_bgr2rgb", "thresh_binary", "thresh_binary_inv", "thresh_trunc",
         "thresh_tozero", "thresh_tozero_inv", "thresh_otsu", "resize_nearest_up",
         "resize_nearest_dn", "resize_nearest_15x", "median_3x3", "morph_erode", "morph_dilate",
         "histogram", "center_crop", "rotate_0", "rotate_90", "rotate_180", "label"}
TOL = {"cvt_bgr2gray": 1.0, "cvt_bgr2hsv": 1.0, "gauss_3x3_s1": 1.0, "gauss_5x5_s15": 1.0,
       "bc_identity": 0, "bc_b15": 0, "resize_linear_up": 1.0, "resize_linear_dn": 1.0,
       "homog_tr": 1e-3, "homog_sc": 1e-3}
same, diff = [], []
for k in keys:
    if k not in a.files or k not in b.files:
        diff.append((k, "missing")); continue
    x, y = a[k], b[k]
    if x.shape != y.shape or x.dtype != y.dtype:
        diff.append((k, f"shape/dtype {x.shape}{x.dtype} vs {y.shape}{y.dtype}")); continue
    if x.dtype.kind == "f":
        tol = TOL.get(k, 1e-4)
        ok = np.allclose(x.astype(np.float64), y.astype(np.float64), rtol=tol, atol=tol) if tol > 0 else np.array_equal(x, y)
    else:
        ok = np.array_equal(x, y)
    (same if ok else diff).append(k)
print(f"cross_vendor: {len(same)} parity / {len(diff)} diff (of {len(keys)})")
for k in diff:
    print("  DIFF", k)
if diff:
    print("RESULT: cross_vendor FAIL", len(diff), "diff ops")
    sys.exit(1)
print("RESULT: cross_vendor PASS", len(same), "ops parity vs vendor reference")
EOF
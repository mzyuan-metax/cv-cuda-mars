#!/usr/bin/env bash
# =============================================================================
# cv-cuda-mars 功能测试一键 runner
#
# 用法（真机）:
#   bash mars/tests/run_all.sh
#
# 环境（可覆盖）:
#   CVCUDA_TEST_PYTHON    测试 venv python（默认 ~/venv-cvcuda-test/bin/python，
#                         需已 pip install 移植 wheel：cvcuda/nvcv + torch 数据面）
#   CVCUDA_VENDOR_PYTHON  厂商参考 venv python（默认 ~/venv-cvcuda-vendor/bin/python；
#                         存在且可导入 cvcuda 时执行厂商交叉对拍，否则该步 SKIP）
#   CUDA_VISIBLE_DEVICES  GPU 选择（默认 1）
#   HPCC_PATH             SDK 路径（默认 /opt/hpcc；未设置时自动 export）
#   CVCUDA_SKIP_SUITE=1   跳过厂商 Python 套件步（默认跑）
#
# 步骤:
#   1 env          环境探针（import / GPU 可见性 / 版本）
#   2 api_surface  API 面计数（cvcuda 233 / nvcv 92 / *_into 53，与厂商参考一致）
#   3 ops_numeric  核心算子 vs numpy/CPU 参考数值对拍
#   4 warp         warp 32-lane 语义实证（OTSU/label  warp 敏感算子 + 确定性）
#   5 suite        上游 Python 测试套件（tests/cvcuda/python，472 例；
#                  已知失败白名单：match float32 x2 = 移植缺陷 KI-CVCUDA-01，
#                  minarearect x1 = 厂商参考自身失败 parity）
#   6 cross_vendor 移植 vs 厂商参考逐算子 dump 对拍（条件步）
#
# 退出码: 0 = 无 FAIL（SKIP 不影响）；1 = 存在 FAIL
# =============================================================================
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
TS="$(date +%Y%m%d-%H%M%S)"
LOGDIR="${CVCUDA_TEST_LOGDIR:-/tmp/cvcuda-tests-$TS}"
mkdir -p "$LOGDIR"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

PY="${CVCUDA_TEST_PYTHON:-$HOME/venv-cvcuda-test/bin/python}"
VENDOR_PY="${CVCUDA_VENDOR_PYTHON:-$HOME/venv-cvcuda-vendor/bin/python}"

# 已知失败白名单（step5；与 AGENTS.md §6 失败定性一致）
KNOWN_FAILS=(
  "test_opmatch.py::test_op_match_content[set_shape2-float32-False-norm_type2]"
  "test_opmatch.py::test_op_match_content[set_shape4-float32-True-norm_type4]"
  "test_opminarearect.py::test_op_minarearect[contourData0-numPointsInContour0-openCvRes0]"
)

NPASS=0; NFAIL=0; NSKIP=0
declare -a SUMMARY

fail() { echo "  !! $*"; }

step() {
  local name="$1"; shift
  local rc=0
  echo "== [$name] $* =="
  "$@" >"$LOGDIR/$name.log" 2>&1 || rc=$?
  local tail_line
  tail_line="$(grep -E "^RESULT:" "$LOGDIR/$name.log" | tail -1)"
  if [ -z "$tail_line" ]; then
    tail_line="$(tail -1 "$LOGDIR/$name.log")"
  fi
  if [ $rc -eq 0 ]; then
    NPASS=$((NPASS+1)); SUMMARY+=("PASS  $name  | $tail_line")
    echo "  -> PASS ($tail_line)"
  elif [ $rc -eq 42 ]; then
    NSKIP=$((NSKIP+1)); SUMMARY+=("SKIP  $name  | $tail_line")
    echo "  -> SKIP ($tail_line)"
  else
    NFAIL=$((NFAIL+1)); SUMMARY+=("FAIL  $name  | $tail_line")
    echo "  -> FAIL ($tail_line); log: $LOGDIR/$name.log"
    tail -5 "$LOGDIR/$name.log" | sed 's/^/     /'
  fi
}

echo "cv-cuda-mars functional tests  ($(date -Is))"
echo "repo=$REPO  py=$PY  gpu=$CUDA_VISIBLE_DEVICES  HPCC_PATH=$HPCC_PATH"
echo "logs=$LOGDIR"
echo

# --- 1. 环境探针 ---
step env "$PY" "$HERE/test_env.py"

# --- 2. API 面 ---
step api_surface "$PY" "$HERE/test_api_surface.py"

# --- 3. 算子数值对拍 ---
step ops_numeric "$PY" "$HERE/test_ops_numeric.py"

# --- 4. warp 语义 ---
step warp "$PY" "$HERE/test_warp_semantics.py"

# --- 5. 上游 Python 套件 ---
if [ "${CVCUDA_SKIP_SUITE:-0}" = "1" ]; then
  NSKIP=$((NSKIP+1)); SUMMARY+=("SKIP  suite       | CVCUDA_SKIP_SUITE=1")
  echo "== [suite] skipped (CVCUDA_SKIP_SUITE=1) =="
elif ! "$PY" -c "import pytest" >/dev/null 2>&1; then
  NSKIP=$((NSKIP+1)); SUMMARY+=("SKIP  suite       | pytest not available in test venv")
  echo "== [suite] skipped (pytest not available) =="
else
  SUITE_LOG="$LOGDIR/suite.log"
  echo "== [suite] upstream python suite (tests/cvcuda/python) =="
  ( cd "$REPO/tests/cvcuda/python" && timeout 900 "$PY" -m pytest -q --tb=no -p no:cacheprovider ) \
    >"$SUITE_LOG" 2>&1
  rc=$?
  summary_line="$(grep -E "^[0-9]+ (passed|failed)|passed|failed" "$SUITE_LOG" | tail -1)"
  # 提取失败用例 ID
  failed_ids="$(grep -E "^FAILED " "$SUITE_LOG" | awk '{print $2}' | sort)"
  unexpected=0
  while IFS= read -r fid; do
    [ -z "$fid" ] && continue
    known=0
    for kf in "${KNOWN_FAILS[@]}"; do
      [ "$fid" = "$kf" ] && known=1 && break
    done
    if [ $known -eq 0 ]; then
      unexpected=1
      fail "unexpected failure: $fid"
    fi
  done <<< "$failed_ids"
  known_cnt=0
  while IFS= read -r fid; do
    [ -z "$fid" ] && continue
    for kf in "${KNOWN_FAILS[@]}"; do [ "$fid" = "$kf" ] && known_cnt=$((known_cnt+1)); done
  done <<< "$failed_ids"
  if [ $unexpected -eq 0 ] && echo "$summary_line" | grep -q "failed"; then
    # 仅白名单失败 => PASS（带注记）
    NPASS=$((NPASS+1))
    SUMMARY+=("PASS  suite       | $summary_line (whitelist-known: $known_cnt)")
    echo "  -> PASS ($summary_line; known-failure whitelist $known_cnt/${#KNOWN_FAILS[@]})"
  elif [ $unexpected -eq 0 ] && echo "$summary_line" | grep -qE "^[0-9]+ passed" && ! echo "$summary_line" | grep -q "failed"; then
    NPASS=$((NPASS+1))
    SUMMARY+=("PASS  suite       | $summary_line (no known failures present)")
    echo "  -> PASS ($summary_line; known-failure cases did not run or all passed)"
  else
    NFAIL=$((NFAIL+1))
    SUMMARY+=("FAIL  suite       | $summary_line (unexpected=$unexpected, rc=$rc)")
    echo "  -> FAIL (unexpected=$unexpected rc=$rc); log: $SUITE_LOG"
  fi
fi

# --- 6. 厂商交叉对拍（条件） ---
if [ ! -x "$VENDOR_PY" ] || ! "$VENDOR_PY" -c "import cvcuda, nvcv" >/dev/null 2>&1; then
  NSKIP=$((NSKIP+1)); SUMMARY+=("SKIP  cross_vendor| vendor venv/package not available ($VENDOR_PY)")
  echo "== [cross_vendor] skipped (vendor package not available) =="
else
  step cross_vendor bash "$HERE/cross_vendor.sh" "$PY" "$VENDOR_PY" "$LOGDIR"
fi

echo
echo "================ SUMMARY ================"
for s in "${SUMMARY[@]}"; do echo "  $s"; done
echo "-----------------------------------------"
echo "  PASS=$NPASS  FAIL=$NFAIL  SKIP=$NSKIP"
echo "  logs: $LOGDIR"
[ $NFAIL -eq 0 ] && echo "  RESULT: ALL PASS" || echo "  RESULT: FAILURES PRESENT"
exit $([ $NFAIL -eq 0 ] && echo 0 || echo 1)
#!/usr/bin/env bash
# cv-cuda-mars 依赖安装（离线感知）
# 用法: bash mars/scripts/install_deps.sh <venv>/bin/python [wheelhouse_dir...]
#
# 行为:
#   - 优先离线: pip install --no-index --find-links <wheelhouse...> -r mars/requirements.txt
#   - wheelhouse 默认: ~/cvcuda-wheelhouse（构建/测试依赖）+ ~/torch-fix-wheels（平台 torch）
#   - 离线缺件时报错并列出缺失包（不静默回退联网）
set -eu
PY="${1:?usage: install_deps.sh <venv>/bin/python [wheelhouse_dir...]}"
shift || true
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
REQ="$REPO/mars/requirements.txt"

LINKS=()
if [ $# -gt 0 ]; then
  for d in "$@"; do LINKS+=(--find-links "$d"); done
else
  for d in "$HOME/cvcuda-wheelhouse" "$HOME/torch-fix-wheels"; do
    [ -d "$d" ] && LINKS+=(--find-links "$d")
  done
fi

echo "installing test deps into: $PY"
"$PY" -m pip install --no-index "${LINKS[@]}" -r "$REQ" || {
  echo "OFFLINE INSTALL FAILED — missing wheels? provide wheelhouse dirs as args:" >&2
  echo "  bash mars/scripts/install_deps.sh $PY /path/to/wheels" >&2
  exit 1
}
echo "deps OK"
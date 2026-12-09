#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:3] == (3,10,20), "Use Python 3.10.20 (set PYTHON_BIN)"'
source /etc/os-release
[ "$ID:$VERSION_ID" = ubuntu:22.04 ] || { echo 'Use Ubuntu 22.04' >&2; exit 2; }
[ "$(id -u)" = 0 ] || { echo 'Run as root inside the benchmark container' >&2; exit 2; }
export DEBIAN_FRONTEND=noninteractive
SOURCES=$(mktemp)
trap 'rm -f "$SOURCES"' EXIT
for suite in jammy jammy-updates jammy-security; do
  printf 'deb [check-valid-until=no] https://snapshot.ubuntu.com/ubuntu/20260918T040000Z %s main restricted universe multiverse\n' "$suite" >> "$SOURCES"
done
APT_OPTS=(-o "Dir::Etc::sourcelist=$SOURCES" -o Dir::Etc::sourceparts=- -o Acquire::Check-Valid-Until=false)
apt-get "${APT_OPTS[@]}" update
mapfile -t PKGS < <("$PYTHON_BIN" - "$ROOT/configs/runtime-ubuntu22.04.json" <<'PY'
import json,sys
for k,v in json.load(open(sys.argv[1])).items(): print(k+'='+v)
PY
)
apt-get "${APT_OPTS[@]}" install -y --no-install-recommends --allow-downgrades "${PKGS[@]}"
apt-get "${APT_OPTS[@]}" install -y --no-install-recommends \
  fonts-bebas-neue fonts-cabin fonts-cascadia-code fonts-comfortaa fonts-dosis \
  fonts-ebgaramond fonts-firacode fonts-ibm-plex fonts-ipafont-gothic \
  fonts-noto-core fonts-noto-extra fonts-noto-cjk fonts-tlwg-loma-otf fonts-ubuntu \
  fonts-unifont fonts-vollkorn fonts-wqy-zenhei \
  xfonts-base xfonts-cyrillic xfonts-scalable
"$PYTHON_BIN" -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/requirements.lock"
"$ROOT/.venv/bin/python" "$ROOT/tools/agent_loop/install_fonts.py"
mkdir -p /usr/local/share/fonts
ln -sfn "$ROOT/assets/fonts" /usr/local/share/fonts/novapptbench-v1
fc-cache -f
if [ "${INSTALL_PROJECT:-1}" = 1 ]; then
  "$ROOT/.venv/bin/python" -m pip install --no-deps --editable "$ROOT"
fi
PLAYWRIGHT_BROWSERS_PATH="$ROOT/.cache/ms-playwright" "$ROOT/.venv/bin/python" -m playwright install chromium

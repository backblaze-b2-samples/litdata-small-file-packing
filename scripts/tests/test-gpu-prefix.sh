#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
entry="$root/infra/gpu-vm/setup.sh"
scratch="$(mktemp -d "$root/.gpu-prefix-test.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"
mkdir -p bin .venv/bin
printf '#!/bin/bash\ntouch "$STARTED"\nexit 99\n' > bin/python
chmod +x bin/python
ln -s ../../bin/python .venv/bin/python
ln -s python bin/python3
ln -s python bin/curl
ln -s python bin/uv
ln -s python bin/nvidia-smi

export PATH="$scratch/bin:$PATH"
export REPORT_DIR="$scratch/report"
export STARTED="$scratch/python-started"
valid='litdata/litdata-small-file-packing/run-example/gpu/'

reject() {
  local name="$1" message="$2" status=0
  shift 2
  "$@" > output 2>&1 || status=$?
  if [[ "$status" != 2 ]] || ! grep -Fq -- "$message" output ||
    [[ -e python-started || -e "$REPORT_DIR" ]]; then
    printf '%s: expected early GPU prefix rejection (exit 2), got exit %s\n' "$name" "$status" >&2
    cat output >&2
    return 1
  fi
  printf 'PASS %s\n' "$name"
}

result=0
reject missing 'B2_SAMPLE_ROOT must match' env -u B2_SAMPLE_ROOT bash "$entry" verify || result=1
reject descendant 'B2_SAMPLE_ROOT must match' env B2_SAMPLE_ROOT="${valid}child/" bash "$entry" verify || result=1
reject unterminated 'B2_SAMPLE_ROOT must match' env B2_SAMPLE_ROOT="${valid%/}" bash "$entry" verify || result=1
reject wrong-sample 'B2_SAMPLE_ROOT must match' env B2_SAMPLE_ROOT='litdata/other-sample/run-example/gpu/' bash "$entry" verify || result=1
reject wrong-phase 'B2_SAMPLE_ROOT must match' env B2_SAMPLE_ROOT="${valid%gpu/}mac/" bash "$entry" verify || result=1
reject unsafe-run 'B2_SAMPLE_ROOT must match' env B2_SAMPLE_ROOT='litdata/litdata-small-file-packing/run-../gpu/' bash "$entry" setup || result=1

status=0
env B2_SAMPLE_ROOT="$valid" bash "$entry" verify > output 2>&1 || status=$?
if [[ "$status" != 0 && -e "$STARTED" && -e "$REPORT_DIR/summary.md" ]]; then
  printf 'PASS accepted-prefix-reaches-host-checks\n'
else
  cat output >&2
  result=1
fi
exit "$result"

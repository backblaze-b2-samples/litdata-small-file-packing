#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
entry="$root/infra/gpu-vm/setup.sh"
scratch="$(mktemp -d "$root/.gpu-prefix-test.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"
mkdir -p bin services/api/.venv/bin
printf '#!/bin/bash\ntouch python-started\nexit 99\n' > bin/python
chmod +x bin/python
ln -s ../../../../bin/python services/api/.venv/bin/python
ln -s python bin/python3
ln -s python bin/curl
ln -s python bin/uv
ln -s python bin/nvidia-smi

export PATH="$scratch/bin:$PATH"
export REPORT_DIR="$scratch/report"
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
reject missing 'SAMPLE_ROOT_PREFIX must match' env -u SAMPLE_ROOT_PREFIX ALLOWED_KEY_PREFIX="$valid" bash "$entry" verify || result=1
reject malformed 'SAMPLE_ROOT_PREFIX must match' env SAMPLE_ROOT_PREFIX="${valid}child/" ALLOWED_KEY_PREFIX="$valid" bash "$entry" verify || result=1
reject outside 'SAMPLE_ROOT_PREFIX must be within' env SAMPLE_ROOT_PREFIX="$valid" ALLOWED_KEY_PREFIX='litdata/litdata-small-file-packing/run-other/' bash "$entry" verify || result=1
reject missing-allowlist 'SAMPLE_ROOT_PREFIX must be within' env -u ALLOWED_KEY_PREFIX SAMPLE_ROOT_PREFIX="$valid" bash "$entry" verify || result=1
reject unterminated-allowlist 'SAMPLE_ROOT_PREFIX must be within' env SAMPLE_ROOT_PREFIX="$valid" ALLOWED_KEY_PREFIX="${valid%/}" bash "$entry" verify || result=1
exit "$result"

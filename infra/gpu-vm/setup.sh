#!/usr/bin/env bash
# Run from the sample repository root on the GPU host.
# Step functions are called by name from run_step.
# shellcheck disable=SC2329
set +x +v
set +e
set -uo pipefail
umask 077

UV_VERSION=0.11.26
REPORT_DIR="${REPORT_DIR:-.local/gpu-reports}"
SUMMARY="$REPORT_DIR/summary.md"
STATE_FILE=".local/gpu-setup.done"
export PATH="$HOME/.local/bin:$PATH"

wait_for_cloud_init() {
  if command -v cloud-init >/dev/null 2>&1; then
    cloud-init status --wait
  fi
}

check_uv() {
  local output product version rest
  output="$(uv --version)" || return 1
  read -r product version rest <<< "$output" || return 1
  if [[ "$product" != uv || "$version" != "$UV_VERSION" ]]; then
    printf 'Expected uv %s, found %s\n' "$UV_VERSION" "$version" >&2
    return 1
  fi
  printf 'uv %s\n' "$version"
}

install_uv() {
  if check_uv 2>/dev/null; then
    return
  fi
  curl -fsSL --connect-timeout 10 --max-time 60 "https://astral.sh/uv/$UV_VERSION/install.sh" |
    UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh
  hash -r
  check_uv
}

configure_caches() {
  local mounts home_mount repo_mount available mount cache
  # Use disk-backed local filesystems in descending order of free space.
  mounts="$(df -k -l -x tmpfs -x devtmpfs -x ramfs --output=avail,target |
    tail -n +2 | sort -k1,1nr)"
  home_mount="$(df --output=target -- "$HOME" | tail -n 1)"
  repo_mount="$(df --output=target -- "$PWD" | tail -n 1)"
  while read -r available mount; do
    [[ "$available" =~ ^[0-9]+$ && -n "$mount" ]] || continue
    cache="${mount%/}/.gpu-sample-cache-$UID"
    if [[ "$mount" == "$home_mount" ]]; then
      cache="$HOME/.cache/gpu-sample"
    elif [[ "$mount" == "$repo_mount" ]]; then
      cache="$PWD/.local/gpu-cache"
    fi
    if [[ ! -L "$cache" ]] && mkdir -p -- "$cache" 2>/dev/null && [[ -O "$cache" ]]; then
      export HF_HOME="$cache/huggingface"
      export UV_CACHE_DIR="$cache/uv"
      export XDG_CACHE_HOME="$cache/xdg"
      export TORCH_HOME="$cache/torch"
      export LITDATA_CACHE_DIR="${LITDATA_CACHE_DIR:-$XDG_CACHE_HOME/litdata}"
      case "$LITDATA_CACHE_DIR" in
        /*) ;;
        *) export LITDATA_CACHE_DIR="$PWD/$LITDATA_CACHE_DIR" ;;
      esac
      export TORCHINDUCTOR_CACHE_DIR="$LITDATA_CACHE_DIR/torchinductor"
      mkdir -p -- "$HF_HOME" "$UV_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TORCHINDUCTOR_CACHE_DIR"
      return
    fi
  done <<< "$mounts"
  printf 'No writable cache location on a local disk. Check mount permissions.\n' >&2
  return 1
}

# Sample-specific setup: install system and application dependencies and prepare models.
sample_setup() {
  export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
  pnpm run setup
  assert_cuda
}

assert_cuda() {
  services/api/.venv/bin/python -c '
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable to the installed PyTorch build")
print(f"CUDA {torch.version.cuda}: {torch.cuda.get_device_name(0)}")
'
}

sample_verify() {
  # The CLI probe requires equal prefixes. Narrow its allowlist to the root
  # already checked against the operator's allowlist.
  export ALLOWED_KEY_PREFIX="$SAMPLE_ROOT_PREFIX"
  export PYTHON_DOTENV_DISABLED=1
  assert_cuda
  services/api/.venv/bin/python -B infra/gpu-vm/verify.py "$REPORT_DIR"
}

require_gpu_prefix() {
  local root="${SAMPLE_ROOT_PREFIX:-}" allowed="${ALLOWED_KEY_PREFIX:-}"
  local pattern='^litdata/litdata-small-file-packing/run-[^/]+/gpu/$'
  if [[ ! "$root" =~ $pattern || "$root" =~ [[:cntrl:][:space:]] ]]; then
    printf 'SAMPLE_ROOT_PREFIX must match %s\n' "$pattern" >&2
    exit 2
  fi
  if [[ "$allowed" != */ || "$root" != "$allowed"* ]]; then
    printf 'SAMPLE_ROOT_PREFIX must be within a slash-terminated ALLOWED_KEY_PREFIX\n' >&2
    exit 2
  fi
}

prepare_sample() {
  local setup_revision finished_revision
  setup_revision="$(cksum < "$0")"
  finished_revision=""
  if [[ -f "$STATE_FILE" ]]; then
    finished_revision="$(cat -- "$STATE_FILE")"
  fi
  if [[ "$finished_revision" == "$setup_revision" ]]; then
    printf 'Sample setup already complete.\n'
    return
  fi
  configure_caches
  sample_setup
  mkdir -p -- "$(dirname -- "$STATE_FILE")"
  printf '%s\n' "$setup_revision" > "$STATE_FILE"
}

verify_sample() {
  configure_caches
  sample_verify
}

check_driver() {
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null
}

record_step() {
  local step="$1" result="$2" log="$3"
  printf '| %s | %s | %s |\n' "$step" "$result" "$log" >> "$SUMMARY" || exit 1
}

case "${1:-setup}" in
  setup|verify) mode="${1:-setup}" ;;
  *) printf 'Usage: %s [setup|verify]\n' "$0" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  printf 'Usage: %s [setup|verify]\n' "$0" >&2
  exit 2
fi

if [[ "$mode" == verify ]]; then
  require_gpu_prefix
fi

mkdir -p -- "$REPORT_DIR" || exit 1
printf '# GPU host report (%s)\n\n| Step | Result | Log |\n|---|---|---|\n' \
  "$mode" > "$SUMMARY" || exit 1

result=0
run_step() {
  local step="$1" log status
  printf 'Running %s\n' "$step"
  if [[ "$mode" == setup ]]; then
    # Installer output stays in the terminal and out of the evidence directory.
    (set -e; "$step")
    status=$?
    log="Terminal"
  else
    log="$mode-$step.log"
    (set -e; "$step") > "$REPORT_DIR/$log" 2>&1
    status=$?
    log="[$log]($log)"
  fi
  if (( status == 0 )); then
    record_step "$step" "PASS" "$log"
  else
    record_step "$step" "FAIL (exit $status)" "$log"
    result=$status
    if [[ "$mode" == setup ]]; then
      printf 'Summary: %s\n' "$SUMMARY"
      exit "$result"
    fi
  fi
}

if [[ "$mode" == setup ]]; then
  run_step wait_for_cloud_init
  run_step install_uv
  run_step prepare_sample
else
  run_step check_driver
  run_step check_uv
  if (( result != 0 )); then
    printf 'Summary: %s\n' "$SUMMARY"
    exit "$result"
  fi
  run_step verify_sample
fi
printf 'Summary: %s\n' "$SUMMARY"
exit "$result"

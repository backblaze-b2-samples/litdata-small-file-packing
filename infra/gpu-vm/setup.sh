#!/usr/bin/env bash
# Run from the sample repository root on the GPU host.
set +x +v
set -euo pipefail
umask 077

UV_VERSION=0.11.26
UV_INSTALLER_SHA256=92fa9085d24c214bb4445cc1da8c15ca9cca8cffb34726240fa08c5302e94ccc
export PATH="$HOME/.local/bin:$PATH"

wait_for_cloud_init() {
  if command -v cloud-init >/dev/null 2>&1; then
    local status=0
    cloud-init status --wait || status=$?
    if (( status != 0 && status != 2 )); then
      printf 'cloud-init status --wait failed (exit %s).\n' "$status" >&2
      return "$status"
    fi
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

install_uv() (
  if check_uv 2>/dev/null; then
    return
  fi
  local installer digest
  installer="$(mktemp)"
  trap 'rm -f -- "$installer"' EXIT
  curl -fsSL --connect-timeout 10 --max-time 60 "https://astral.sh/uv/$UV_VERSION/install.sh" -o "$installer"
  digest="$(sha256sum < "$installer")"
  if [[ "${digest%% *}" != "$UV_INSTALLER_SHA256" ]]; then
    printf 'uv %s installer SHA-256 does not match the pinned digest.\n' "$UV_VERSION" >&2
    return 1
  fi
  UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh "$installer"
  hash -r
  check_uv
)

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
      export TMPDIR="$LITDATA_CACHE_DIR/tmp"
      mkdir -p -- "$HF_HOME" "$UV_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR"
      return
    fi
  done <<< "$mounts"
  printf 'No writable cache location on a local disk. Check mount permissions.\n' >&2
  return 1
}

sample_setup() {
  export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
  uv sync --locked --all-extras
  assert_cuda
}

assert_cuda() {
  .venv/bin/python -c '
import torch
from examples.bridgedata._cli import emit

if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable to the installed PyTorch build")
emit(f"CUDA {torch.version.cuda}: {torch.cuda.get_device_name(0)}")
'
}

if (( $# > 1 )) || [[ "${1-setup}" != setup ]]; then
  printf 'Usage: bash infra/gpu-vm/setup.sh [setup]\n' >&2
  exit 2
fi

wait_for_cloud_init
install_uv
configure_caches
sample_setup

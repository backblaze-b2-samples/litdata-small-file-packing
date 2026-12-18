#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
base='https://rail.eecs.berkeley.edu/datasets/bridge_release/raw/bridge_data_v2'
episode='datacol2_robot_desk/fold_cloth/25/2023-02-13_14-51-28/raw/traj_group0/traj0/images0'
output='bridgedata-v2'
steps=(0 8 16 25 33 42)

if command -v shasum >/dev/null 2>&1; then
  sha256=(shasum -a 256)
else
  sha256=(sha256sum)
fi

mkdir -p -- "$output"
staging="$(mktemp -d "$output/.fetch.XXXXXX")"
trap 'rm -rf -- "$staging"' EXIT

for step in "${steps[@]}"; do
  name="im_$step.jpg"
  relative="$episode/$name"
  expected="$(awk -v path="$relative" '$2 == path {print $1}' bridgedata-v2.sha256)"
  if [[ ! "$expected" =~ ^[[:xdigit:]]{64}$ ]]; then
    printf 'Missing or invalid manifest digest for %s\n' "$relative" >&2
    exit 1
  fi

  curl --fail --silent --show-error --proto '=https' --connect-timeout 5 --max-time 12 \
    --retry 2 --retry-max-time 20 --user-agent 'litdata-small-file-packing-sample/1.0' \
    --output "$staging/$name" "$base/$relative"
  actual="$("${sha256[@]}" "$staging/$name")"
  if [[ "${actual%% *}" != "$expected" ]]; then
    printf 'SHA-256 mismatch for %s\n' "$relative" >&2
    exit 1
  fi
  mv -f -- "$staging/$name" "$output/$name"
done

printf 'Downloaded %s verified frames into examples/%s/\n' "${#steps[@]}" "$output"

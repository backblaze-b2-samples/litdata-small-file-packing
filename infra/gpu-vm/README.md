# Prepare a Linux VM for BridgeData

Use a Linux x86-64 VM with an NVIDIA GPU, a driver compatible with the locked PyTorch build, Bash, GNU coreutils, curl, and writable local disk. Run `nvidia-smi` to check the driver. Clone the repository on the VM and run these commands from its root. When setup needs to install uv, it verifies the downloaded installer against a pinned SHA-256 digest before running it. The script selects disk-backed caches, installs the locked environment, and checks CUDA in PyTorch.

```bash
bash infra/gpu-vm/setup.sh
source .venv/bin/activate
```

For the comparison and training commands, choose a directory on local disk with room for the training cache and temporary files. This example uses the clone's filesystem. Use a different mount if the clone is on a RAM-backed filesystem.

```bash
mkdir -p "$PWD/.work/tmp"
export TMPDIR="$PWD/.work/tmp"
```

Follow the [BridgeData walkthrough](../../docs/walkthrough.md) with the same B2 bucket, root, and dataset name on both machines. [B2 setup](../../docs/setup-b2.md)

- Run steps 1 through 5 on the machine where you prepare the data.
- Run steps 6 through 8 on the GPU VM.
- Run steps 9 and 10 on either machine.

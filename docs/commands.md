# Run the sample from a terminal

For local setup and developer checks, see the [command index](dev-workflows.md#commands).
For bucket and key settings, see [Set up Backblaze B2](setup-b2.md).

## Fetch and inspect a local shard

Run these commands from the repository root after installing dependencies.
The fetcher prints the verified path under `examples/bridgedata-v2/`. The
inspection command verifies the cached file again and prints the episode,
step, and camera counts, a few instructions, and one state and action pair.
Pass `--row N` to either command to select another catalog row, or pass the
printed path directly to `inspect-shard`. Both commands work without B2
configuration.

```bash
bash examples/fetch.sh
services/api/.venv/bin/python services/api/scripts/litpack.py inspect-shard --row 1
```

## Import, inspect, compare and train

These commands use the same services as the web app. The first imports and
packs the default BridgeData V2 RLDS shard selection. The last packs another version using
the raw JPEG and step JSON objects already in B2. Use a dataset name unique to your prefix.

```bash
cd services/api
.venv/bin/python scripts/litpack.py import-bridge --dataset bridge-rlds --chunk-bytes 16MB
.venv/bin/python scripts/litpack.py inspect --dataset bridge-rlds --version 1 --position 0
.venv/bin/python scripts/litpack.py benchmark --dataset bridge-rlds --version 1 --items 2000
.venv/bin/python scripts/litpack.py train --dataset bridge-rlds --version 1 --max-steps 200
.venv/bin/python scripts/litpack.py optimize --dataset bridge-rlds --chunk-bytes 64MB
```

The commands print JSON. The training report includes held-out action MSE
and gripper accuracy with baselines, split counts, train and validation loss,
and the selected checkpoint epoch and key. Open the web app with the same B2
configuration to see and delete the dataset and its runs. Follow the
[cleanup step](walkthrough.md#7-delete-the-sample-dataset).

## Run on another host

Use the [GPU host guide](../infra/gpu-vm/README.md) for setup and a scoped
headless GPU run. To stream an existing version from another machine, give
that machine access to the same bucket and prefix, then pass the dataset ID
and version to `train` or `benchmark`.

For web deployment, follow the [Railway delivery contract](../infra/railway/README.md).
Run one API replica so the in-process worker owns the queue. The Next.js
frontend submits jobs to FastAPI. The worker reconstructs and stages raw step objects, packs
them locally, and saves datasets and runs in B2. The CLI submits jobs through
the same service layer. See [Architecture](../ARCHITECTURE.md) for service
boundaries and data flow.

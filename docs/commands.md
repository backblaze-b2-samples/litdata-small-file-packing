# Run the sample from a terminal

For local setup and developer checks, see the [command index](dev-workflows.md#commands).
For bucket and key settings, see [Set up Backblaze B2](setup-b2.md).

## Import, inspect, compare and train

These commands use the same services as the web app. The first imports and
packs the default BridgeData V2 RLDS shard selection. The last packs another version using
the original JPEGs already in B2. Use a dataset name unique to your prefix.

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
frontend submits jobs to FastAPI. The worker stages original JPEGs, packs
them locally, and saves datasets and runs in B2. The CLI submits jobs through
the same service layer. See [Architecture](../ARCHITECTURE.md) for service
boundaries and data flow.

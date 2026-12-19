# Feature: Streaming Training

Train a small model to identify which of two camera frames from the same
BridgeData V2 episode came first.

## Start a run

Choose **Train** on a packed dataset, set pairs per batch and the optimizer
step limit, then choose **Start run**. **Full epoch** trains once on every
training pair. The API host selects CUDA, Apple MPS or CPU.

```bash
cd services/api
.venv/bin/python scripts/litpack.py train --dataset bridge-rlds --version 1 --max-steps 200
```

## How training works

1. Select episodes with at least two frames separated by five or more steps.
   A seeded split reserves roughly one fifth of eligible episodes for held-out
   evaluation, with at least one episode on each side.
2. Validate the local LitData index snapshot before opening the dataset.
   Stream steps in manifest order and verify each step's aggregate checksum and provenance
   before using it.
3. Pair frames from the same episode and include both orientations. Each pair
   is labelled 1 when the left frame came first and 0 otherwise.
4. Decode the first retained camera per step to bounded RGB, resize to 48 by 48, and pass the two pixel
   tensors through a shared image encoder and binary head. Episode IDs and step
   numbers determine the split and labels.
5. Evaluate all held-out pairs after training, with updates disabled.

## Results

The report shows training loss by optimizer step, held-out accuracy, training
pair presentations across all steps, held-out pair count, and the checkpoint
download. The training stream uses one ordered reader. Read benchmarks retain
their separate DataLoader worker option.

`checkpoint.pt` contains the state dict and primitive run configuration.
`service/model.py::load_checkpoint` loads it on CPU with `weights_only=True`.

## Verification

`tests/test_bridge_training.py` streams real LitData fixture chunks on CPU and
checks episode disjointness, both orientations, image-only inputs, insufficient
episodes, loss reduction, held-out accuracy and checkpoint loading.

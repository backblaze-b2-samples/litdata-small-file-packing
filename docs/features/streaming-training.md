# Feature: Streaming Training

Train from BridgeData V2 steps streamed from B2. The model predicts robot
actions from the camera image, robot state, and language instruction.

## Start a run

Choose **Train** on a packed dataset, set the batch size and optimizer step
limit, then choose **Start run**. **Full epoch** trains once on all eligible
fit steps. The API host selects CUDA, Apple MPS or CPU.

```bash
cd services/api
.venv/bin/python scripts/litpack.py train --dataset bridge-rlds --version 1 --max-steps 200
```

## How training works

1. Shuffle sorted episode IDs with a fixed seed and assign whole episodes
   to fit, validation and held-out splits, roughly 70/15/15. Training requires
   at least three episodes and at least one eligible step in each split.
2. Open the ordered stream through a validated LitData index. Verify each
   step against the manifest. Steps missing a real camera 0 view stay in the
   packed dataset and are counted as excluded from the model.
3. Compute state and action means and population standard deviations from
   eligible fit steps, using a standard deviation floor of `1e-6`. Decode
   camera 0 with the existing JPEG bounds and resize to 64 by 64 RGB. The
   original JPEG bytes remain available for inspection.
4. Fit a small CNN and MLP with mean squared error (MSE) on standardized
   actions. Concatenate image features, standardized state and a
   mean-pooled 32-dimensional instruction embedding before the MLP. The
   vocabulary uses the first 4,096 distinct words from eligible fit steps
   in manifest order, with IDs assigned by sorted word. Tokenization takes
   up to 64 lowercase alphanumeric words from the first 1,024 characters.
   Unseen words use an unknown token. Instructions with no words use a
   learnable `EMPTY` token, and their steps remain eligible. Check validation
   loss after each fit epoch, including a final partial epoch. A run stops after
   three epochs without improvement, at 20 epochs, or at its step limit.
   Full-epoch mode uses one fit pass and one validation pass.
5. Restore the weights with the lowest validation loss and evaluate once on
   the held-out episodes. Ties in validation loss keep the earlier checkpoint.

While a run trains, its progress bar fills from 5% to 25% during the one
ordered pass of steps 2 and 3 (the status line counts the steps verified),
then from 25% to 95% with the optimizer steps, reported for each of the first
ten steps and every tenth step after that.

## Results

The loss curve shows training progress on steps streamed from B2. The training
step is a demonstration of B2 streaming only.

`checkpoint.pt` contains the selected weights, normalization statistics,
the instruction vocabulary, split seed and selected epoch.
`service/model.py::load_checkpoint` loads behavior-cloning checkpoints on CPU
with `weights_only=True`, including earlier behavior-cloning checkpoints.

## Verification

`tests/test_bridge_training.py` streams packed TFRecord fixture steps on CPU.
It checks episode splitting, fit-only normalization, selected weights and
held-out metrics calculated independently from the reloaded checkpoint.

# BridgeData V2 walkthrough

## 1. Fetch and inspect a shard

Clone the sample and install dependencies using the
[quick start](../README.md#quick-start). Follow the [B2 setup guide](setup-b2.md)
for the app. From the repository root, fetch and inspect the first entry in
`examples/bridgedata-v2-shards.tsv`.

```bash
bash examples/fetch.sh
services/api/.venv/bin/python services/api/scripts/litpack.py inspect-shard --row 1
```

**Expected:**

- The fetcher prints a verified TFRecord path under `examples/bridgedata-v2/`.
  It checks the whole shard against the catalog's size and SHA-256 pins.
- Local inspection rechecks the pins and lists episodes, steps, a few
  instructions, the number of kept views per camera, the number of black
  placeholders omitted, and a sample step's state and action. Inspection is
  read-only and works without B2 configuration.

Run `pnpm dev` and open `http://localhost:3000`.

## 2. Create and pack a dataset

In "Datasets", open "New dataset", enter `bridge-rlds`, leave the chunk
size at 16 MB, and select "Create and pack". The app imports the first three
train shards and reuses the first shard from the local example cache.

**Expected:**

- After verifying the shards, the job writes one JPEG per real camera view
  and one JSON per step, omits black placeholders, and packs v1. JPEG bytes
  match the source views.
- B2 holds the raw step objects, the manifest and the packed version.

**In the app:** Wait for "Overview" to show the finished job and for the
packed version to list its chunk files.

## 3. Read a packed step

In "Item inspector", enter `0` and select "Read item". The position is the
location in the packed dataset. The stored index identifies the manifest entry.

**Expected:**

- The inspector shows the retained camera views, and the aggregate checksum matches the raw manifest.

**In the app:** Check "Episode", "Step", "Language instruction", "State", and "Action". The panel shows
"Checksum matches the raw manifest" and links to "BridgeData V2" and "CC BY 4.0".

## 4. Compare packed and per-file reads

On the dataset page, under "Next step:" in "Overview", select the benchmark
button for v1 and choose "Start run" using the defaults.

**Expected:**

- The report compares a cold packed read with one GET per original camera JPEG
  and one GET per step JSON for the same manifest steps. It shows elapsed time, bytes, and request counts for each side.

**In the app:** Check that the digests for "Packed (LitData chunks)" and
"One GET per file" match and both checksum mismatch counts are zero.

## 5. Train to predict robot actions

Return to the dataset, select the train button for v1 under "Next step:", and
choose "Start run" with the defaults. The model takes the main camera image (camera 0) resized to 64 x 64
pixels and the seven state values for that step. It learns to predict the
seven action values recorded for the same step. The app assigns whole
episodes to fit, validation, and held-out groups. Fit episodes train the
model, validation episodes choose the checkpoint with the lowest validation
loss, and held-out episodes evaluate that selected checkpoint.

**Expected:**

- **Held-out action MSE** averages squared differences between predicted and
  recorded action values. Compare it with the error from always predicting
  the mean action from the fit episodes. Lower values indicate smaller
  squared errors.
- **Per-dimension errors** report MSE for each of the seven action values.
  Use them to see which components contribute most to the overall error.
- **Held-out gripper accuracy** is the fraction of open or closed predictions
  that match the recorded gripper action. Compare it with the accuracy from
  always predicting the most common gripper class in the fit episodes.

**In the app:** Review the fit and validation loss curves, the selected
checkpoint epoch, and the held-out metrics alongside their baselines.
Download the selected checkpoint from the completed report.

## 6. Check the stored files

Open "Files" and browse the sample's B2 prefix.

**Expected:**

- Raw camera JPEGs and step JSON live in `litdata/raw/bridgedata/bridge-rlds/`. Version files
  and the raw manifest live in `litdata/optimized/bridge-rlds/`.
  The runs each have a folder under `litdata/reports/`.

**In the app:** Open the `litdata/` folder if it appears in the browser, then
check the `raw/`, `optimized/`, and `reports/` folders.

## 7. Delete the sample dataset

After the runs finish, use "Delete dataset" under "Danger zone" on the dataset
page, then confirm with "Delete".

**Expected:**

- The app removes this dataset's raw step objects, packed versions, and run reports,
  including the checkpoint.

**In the app:** Check that `bridge-rlds` is absent from "Datasets".
The verified shard cache remains local to this checkout.

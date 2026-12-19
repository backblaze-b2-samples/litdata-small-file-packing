# BridgeData V2 walkthrough

## 1. Set up and start the app

Clone the sample using the [quick start](../README.md#quick-start) and run
`pnpm run setup`. Configure the bucket and key with the
[B2 setup guide](setup-b2.md), then run `pnpm dev`. In a second terminal,
run the example fetcher from the repository root.

```bash
bash examples/fetch.sh
```

**Expected:**

- Six JPEGs appear in `examples/bridgedata-v2/`. Open them in step order
  to see how the scene changes across one episode before inspecting
  the packed views in step 3. The app uses the first three official RLDS
  train shards for the dataset.

**In the app:** Open `http://localhost:3000` and check that "Datasets" is
available in the sidebar.

## 2. Create and pack a dataset

In "Datasets", open "New dataset", enter `bridge-rlds`, leave the chunk
size at 16 MB, and select "Create and pack".

**Expected:**

- The job verifies the RLDS shards, uploads the original camera bytes and step JSON, and packs v1.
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

## 4. Train to predict frame order

In the run panel, select "Train" and choose "Start run" using the defaults.

**Expected:**

- The model receives two frames from the same episode and uses only their pixels
  to predict which frame came first. The known order in the original episode
  is the label. Training episodes and held-out episodes never overlap.
- Held-out accuracy is the share of held-out pairs the model orders correctly.
  A score of 0.5 is chance on this balanced task.

**In the app:** Check the loss chart, then check "Held-out accuracy",
"Held-out pairs", and "Download checkpoint.pt" on the completed report.

## 5. Compare packed and per-file reads

Return to the dataset, select "Benchmark reads" in the run panel, and choose
"Start run" using the defaults.

**Expected:**

- The report compares a cold packed read with one GET per original camera JPEG
  and one GET per step JSON for the same manifest steps. It shows elapsed time, bytes, and request counts for each side.

**In the app:** Check that the digests for "Packed (LitData chunks)" and
"One GET per file" match and both checksum mismatch counts are zero.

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
The optional JPEGs and the verified shard cache are local to this checkout.

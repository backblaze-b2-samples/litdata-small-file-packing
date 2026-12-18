# Walkthrough

## 1. Set up and start the app

From a fresh clone, install the frontend and API dependencies.

```bash
pnpm run setup
```

Create the private bucket and sample key, then configure the app using the
[B2 setup guide](setup-b2.md).

```bash
pnpm dev
```

**Expected:**

- The dashboard opens at `http://localhost:3000` with the default ports.
- The API's interactive documentation opens at `http://localhost:8000/docs` with the default ports.

## 2. Create and pack a dataset

Open "Datasets", select "New dataset", and enter `sensor-demo` in "Name".
Keep "Synthetic generator", set "Items" to "2,000 items (6,000 files)" and
"Chunk size" to "16MB", then select "Create and pack".
The generator supplies a camera frame, lidar sweep and telemetry record for
each item.

**Expected:**

- The dataset detail page shows a packed version with 2,000 items.
- "Chunks" lists the version's chunk files and index.
- B2 holds generated files under `litdata/raw/` and the packed version under `litdata/optimized/<dataset-id>/v1/`.

## 3. Read a packed item

In "Item inspector", enter position `0` and select "Read item" to retrieve
one item through LitData.

**Expected:**

- The inspector shows the packed position and stored item index.
- The camera frame, label, lidar plot and telemetry appear together.

## 4. Train from the packed version

Select "Train" in the run panel, leave the default settings and select
"Start run". The model uses camera, lidar and telemetry inputs to predict
the generator's class label.

**Expected:**

- The run page shows training loss and throughput after the run finishes.
- The run writes `checkpoint.pt`, `metrics.jsonl` and `report.json` under `litdata/reports/<run-id>/`.

## 5. Compare packed and per-file reads

Return to the dataset, select "Benchmark reads", then select "Start run".
The benchmark reads the same selected items through LitData and through one
B2 GET per raw file.

**Expected:**

- The run report shows read duration and request counts for both paths.

## 6. Delete the demo dataset

After the runs finish, return to the dataset page, open "Delete dataset" and
confirm with "Delete".

**Expected:**

- The dataset disappears from "Datasets".
- The app removes the dataset's generated raw files, packed versions and run reports from B2.

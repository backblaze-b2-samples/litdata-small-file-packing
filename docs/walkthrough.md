# BridgeData V2 walkthrough

## 1. Set up and start the app

Follow the [quick start](../README.md#quick-start) and
[B2 setup guide](setup-b2.md). Open the local web app.

## 2. Create and pack a dataset

Open **Datasets**, choose **New dataset**, enter `bridge-fold-cloth`, and
choose **Create and pack**. Keep the 16 MB chunk size for the default subset.

- Expected: The overview shows episode discovery, JPEG import and packing.
- Expected: The first version becomes ready and lists chunks. B2 holds both the
  untouched JPEGs and the packed version.

## 3. Read a packed item

On the dataset page, enter position `0` in **Item inspector** and choose
**Read item**.

- Expected: The preview shows the frame with its episode, step, task and source
  credit. The SHA-256 check matches the raw manifest.

## 4. Train from the packed version

Choose **Train on v1** and **Start run**. The model learns which of two frames
from one episode came first; separate episodes supply the evaluation pairs.

- Expected: The training chart shows loss by step. The completed report shows
  held-out accuracy, training and held-out pair counts, and **Download checkpoint.pt**.

## 5. Compare packed and per-file reads

Return to the dataset, choose **Benchmark v1**, and start a read benchmark.

- Expected: The report compares cold packed reads with one GET per original
  JPEG for the same frames, including request counts, bytes and elapsed time.

## 6. Delete the demo dataset

After both jobs finish, open **Danger zone** on the dataset page and confirm
**Delete dataset**.

- Expected: The app removes the dataset's owned JPEGs, packed versions, and
  run reports from B2.

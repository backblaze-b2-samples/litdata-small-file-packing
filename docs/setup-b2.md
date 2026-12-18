# Set up Backblaze B2

The sample uses one private bucket for raw files, packed LitData chunks and run
reports. For account-level instructions, see
[Create and Manage Buckets](https://www.backblaze.com/docs/cloud-storage-create-and-manage-buckets),
[Create and Manage App Keys](https://www.backblaze.com/docs/cloud-storage-create-and-manage-app-keys)
and [Install the B2 Command-Line Tool](https://www.backblaze.com/docs/cloud-storage-command-line-tools).

## Keys

| Variables | Capabilities | File name prefix | Used for |
| --- | --- | --- | --- |
| `B2_APPLICATION_KEY_ID`, `B2_APPLICATION_KEY` | `listBuckets,listFiles,readFiles,writeFiles,deleteFiles` | `litdata/` | Check the configured bucket, list and read raw files and chunks, write packed versions and reports, and delete sample objects. |

Copy the values into the local `.env` created by `pnpm run setup`. Set
`B2_APPLICATION_KEY_ID` to the key ID, `B2_APPLICATION_KEY` to its secret,
`B2_BUCKET_NAME` to the bucket name, and `B2_REGION` to the region shown in the
bucket's S3 endpoint, such as `us-west-004`.

Set `ALLOWED_KEY_PREFIX=litdata/` in `.env` and keep
`SAMPLE_ROOT_PREFIX` at its default `litdata/`. The Files page uses
`ALLOWED_KEY_PREFIX` as its listing root and restricts object operations to
that prefix. B2 enforces the prefix separately through the application key.

## Web console

Create the bucket as **Private**. In **Application Keys**, click **Add a New
Application Key** and use these settings if creating the key in the console.
Use the CLI below to specify the exact capabilities explicitly.

| Field | Value |
| --- | --- |
| App key name | `litdata-sample` |
| Allow Access to Bucket(s) | Your private bucket |
| Allow List All Bucket Names | Off |
| Access type | Read and Write |
| File name prefix | `litdata/` |
| Duration (seconds) | Optional expiration |

Copy the key ID and secret when you create the key. The console displays the
secret once. Use `b2 key list --long` to compare the bucket, prefix and
capabilities with the table above. Use the CLI to create the key if its
capabilities differ.

## B2 CLI

Use a separate shell without the sample key variables exported. Authorize
with an administrative key that can create buckets and application keys.
The CLI prompts for its key ID and secret.

```bash
b2 account authorize
```

Replace `your-unique-bucket-name` with your chosen name. Run the bucket creation
command if you have not already created the bucket in the console.

```bash
BUCKET_NAME=your-unique-bucket-name
b2 bucket create "$BUCKET_NAME" allPrivate
```

Create the sample key and save the key ID and secret it returns.

```bash
b2 key create --bucket "$BUCKET_NAME" --name-prefix litdata/ litdata-sample listBuckets,listFiles,readFiles,writeFiles,deleteFiles
```

Check the new key's permissions, then clear the CLI's cached authorization.

```bash
b2 key list --long
b2 account clear
```

## If it does not work

| What you see | What to check |
| --- | --- |
| `AccessDenied` when listing or packing | Check the key's bucket and `litdata/` prefix, and set `ALLOWED_KEY_PREFIX=litdata/` and `SAMPLE_ROOT_PREFIX=litdata/`. |
| `SignatureDoesNotMatch` or `InvalidAccessKeyId` | Make sure the ID and secret belong to the same key and the region matches the bucket endpoint. |
| Missing B2 settings | Fill in the four required `B2_*` values in the local configuration and start the sample from the repository root. |

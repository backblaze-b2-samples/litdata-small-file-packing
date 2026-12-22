# Set up Backblaze B2

Use a private bucket for raw files, packed versions, and run files. Backblaze documents the account-level steps. [Create and Manage Buckets](https://www.backblaze.com/docs/cloud-storage-create-and-manage-buckets), [Create and Manage App Keys](https://www.backblaze.com/docs/cloud-storage-create-and-manage-app-keys), [Install the B2 Command-Line Tool](https://www.backblaze.com/docs/cloud-storage-command-line-tools)

Choose the sample root before creating the application key. This command gives the root the sample's name and a UTC timestamp. Save the value and re-export that same value in any new shell used for the run.

```bash
export B2_SAMPLE_ROOT="litdata-small-file-packing/$(date -u +%Y%m%dT%H%M%SZ)/"
```

**A prefix-scoped key works only under the root it was created for.** Use the same slash-terminated root for the entire run. The core CLI accepts `B2_SAMPLE_ROOT` or a `--prefix` override after the subcommand.

## Keys

| Variables | Capability | Used for under the configured bucket and root |
| --- | --- | --- |
| `B2_APPLICATION_KEY_ID`, `B2_APPLICATION_KEY` | `listFiles` | List objects and object versions for sources, records, and cleanup. |
| Same key | `readFiles` | Read objects, check object metadata with HEAD, and download chunks, including ranged GETs. |
| Same key | `writeFiles` | Upload files and write manifests, indexes, and run records. |
| Same key | `deleteFiles` | Remove named object versions and delete markers. |

The clients address the configured bucket directly. They do not need `listBuckets` to discover it. See the [S3 storage calls](../src/b2_dataset_chunks/storage.py), [access error handling](../src/b2_dataset_chunks/storage_errors.py), and [LitData downloader](../src/b2_dataset_chunks/litdata_io.py).

Set the following as environment variables or in a local `.env` in the directory where you run the command. You can use the placeholder file `.env.example` as a starting point. Exported values take precedence.

| Variable | Value |
| --- | --- |
| `B2_APPLICATION_KEY_ID` | The scoped key ID. |
| `B2_APPLICATION_KEY` | The corresponding scoped key secret. |
| `B2_BUCKET_NAME` | The private bucket name. |
| `B2_REGION` | The portion of the bucket's S3 endpoint between `s3.` and `.backblazeb2.com`, for example `us-west-004`. |
| `B2_SAMPLE_ROOT` | The same root you exported before key creation. |
| `B2_PUBLIC_URL_BASE` | Optional. Leave unset for this workflow. |

## Console settings

Set the bucket to **Private**. Under **Application Keys**, choose **Add a New Application Key**.

| Field | Value |
| --- | --- |
| App key name | `litdata-sample` |
| Allow Access to Bucket(s) | The configured private bucket. |
| Allow List All Bucket Names | Off |
| Access type | Read and Write |
| File name prefix | The exact value of `B2_SAMPLE_ROOT`, including the trailing slash. |
| Duration (seconds) | Optional expiration. |

Save the key ID and secret when you create the key. The console shows the secret once. Verify the exact capabilities with `b2 key list --long`. Use the CLI instructions below when you need to specify those capabilities explicitly.

## B2 CLI

Use the master application key for setup only. Use a setup shell without the sample key ID and secret exported. Otherwise the `b2` CLI can use those variables in place of its cached authorization. Authorization prompts for the ID and secret so they stay out of shell history. If you generate a new master application key in the console, it invalidates the previous one.

```bash
b2 account authorize
```

In the setup shell, use the value of `B2_SAMPLE_ROOT` chosen above. Enter the name of the private bucket that the sample will use. Run the create command only if you still need to create it.

```bash
printf 'Private B2 bucket name: '
read -r SAMPLE_BUCKET_NAME
```

```bash
b2 bucket create "$SAMPLE_BUCKET_NAME" allPrivate
```

Create an application key scoped to the sample's root. Save the key ID and secret that the command returns in your local configuration.

```bash
b2 key create --bucket "$SAMPLE_BUCKET_NAME" --name-prefix "$B2_SAMPLE_ROOT" litdata-sample listFiles,readFiles,writeFiles,deleteFiles
```

Check the returned key's bucket, prefix, and capabilities. Clear the cached master authorization once setup is complete.

```bash
b2 key list --long
b2 account clear
```

## Existing files outside the root

With `--from-prefix`, the same application key also needs `listFiles` and `readFiles` on the source prefix in the configured bucket. A key restricted to the write root cannot read a source outside it. Use a key scoped to the nearest prefix that contains both, or a bucket-scoped key if the prefixes share no parent. The tool limits its source access to the named prefix and keeps all writes and deletes inside the explicit sample root. [Pack files already in B2](adapt.md#pack-files-already-in-b2)

## If it does not work

| What you see | What to check |
| --- | --- |
| B2 access denied for a prefix | Compare the reported prefix with the key's bucket, capabilities, and file name prefix. For a source outside the root, check that the key covers that source too. |
| A key or signature error | Check that the key ID and secret are from the same key and that the region matches the bucket endpoint. If needed, create a scoped replacement key. |
| Missing B2 configuration variables | Set the listed variables in the shell or the local `.env` in the current directory. Export the original root or pass it with `--prefix`. |
| The B2 CLI acts with an unexpected key | Remove the sample key exports from the setup shell before authorizing the CLI. |
| A timeout or connection failure | Check network access to the bucket's S3 endpoint, then retry the command. |

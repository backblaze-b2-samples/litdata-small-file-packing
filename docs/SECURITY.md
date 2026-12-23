# Security

- Use a private bucket and a key limited to the sample root and the B2 capabilities the workflow uses. Allow extra read reach only when using an existing source prefix. [Key setup](setup-b2.md)
- Keep the application key in the environment or an ignored local `.env`. Use the master key only for setup. [Repository secret rules](../AGENTS.md#secret-handling)
- Use only trusted local Python with `--item-fn`. The function runs with the caller's permissions and can access inherited environment values.
- Local discovery rejects symlinks and filters `.git`, `.env`, `.envrc`, `.env.*`, `.envrc.*`, and `*.env` case-insensitively. Environment template suffixes `example`, `template`, `sample`, and `dist` are allowed. Review all inputs before using the override.
- The reader allows only a fixed scalar layout and known serializers. It verifies the index before loading any item and rejects pickle in packed data. BridgeData bounds the checkpoint file size before using PyTorch's weights-only loader, then checks the expected fields and metadata. [Index validation](../src/b2_dataset_chunks/litdata_io.py), [checkpoint loader](../examples/bridgedata/model.py)
- Exports use a validated destination and refuse links and overwrites. Deletion works from matching ownership records, with a preview and confirmation by default. [Local file handling](../src/b2_dataset_chunks/local_files.py), [storage catalog](../src/b2_dataset_chunks/catalog.py)

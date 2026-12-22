# Known technical limitations

| Limitation | Current handling | Revisit when |
| --- | --- | --- |
| LitData's B2 download integration uses pinned internals. | The transport and index guard live in one module, with offline and live request coverage. | A public API can carry the verified index, B2 client settings, and request hook into workers. |
| Packing needs local staging and verifies the complete output before publishing. | The packer checks free space and writes the readiness marker last. | A verified incremental packing flow can preserve the same integrity and publication checks. |
| Mutations assume one writer per dataset. | Use separate datasets or roots for parallel writers. | A workflow needs concurrent publication to the same dataset. |

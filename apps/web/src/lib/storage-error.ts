import { createElement, Fragment } from "react";
import type { StorageAccessDeniedDetail } from "@litdata-small-file-packing/shared";

export const B2_SETUP_GUIDE_URL =
  "https://github.com/backblaze-b2-samples/litdata-small-file-packing/blob/main/docs/setup-b2.md";

export function StorageErrorDescription({
  message,
  storageError,
}: {
  message: string;
  storageError?: StorageAccessDeniedDetail | null;
}) {
  if (!storageError) return message;
  return createElement(
    Fragment,
    null,
    "B2 access denied for ",
    storageError.prefix ? createElement("code", null, storageError.prefix) : "the bucket root",
    ". Check application key permissions in the ",
    createElement("a", { href: B2_SETUP_GUIDE_URL, className: "underline underline-offset-4" }, "B2 setup guide"),
    ".",
  );
}

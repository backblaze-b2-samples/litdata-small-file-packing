<!-- last_verified: 2026-11-28 -->
# Feature: Settings

## Purpose
Let a user pick the theme and save run-form defaults (batch size, workers, steps, concurrency, benchmark items) once instead of on every run.

## Used By
- UI: `/settings` page (`SettingsForm`); the saved defaults pre-select the run panel on `/datasets/[id]`
- API: none. There is no account system
- Storage: `next-themes`' own key for Theme; `localStorage` key `litdata-small-file-packing-run-defaults` for run defaults

## Core Functions
- `apps/web/src/lib/theme-preference.ts`: `THEME_OPTIONS`, `DEFAULT_THEME`, `normalizeTheme()`
- `apps/web/src/lib/run-defaults.ts`: `loadRunDefaults()`, `saveRunDefaults()`; returns only fields the user saved and drops values the forms no longer offer
- `apps/web/src/lib/settings-schema.ts`: zod rules for the form
- `apps/web/src/lib/form-options.ts`: the finite choices and guidance values every form shares
- `apps/web/src/components/settings/settings-form.tsx`: the form

## Canonical Files
- Preference persistence pattern: `apps/web/src/lib/run-defaults.ts`

## Inputs
- theme: `light | dark | system`
- batch_size (32, 64, 128), num_workers (0, 2, 4), max_steps (50, 200, 1,000), per_object_concurrency (8, 32, 64), benchmark_items (500, 2,000, all); each may be "No default"

## Outputs
- Theme applied immediately and persisted by `next-themes`
- Run defaults in `localStorage`; nothing is sent to the API

## Flow
- The form hydrates from `next-themes` and `loadRunDefaults()` after mount. Its selects ignore the empty `onValueChange("")` Radix fires while `form.reset` changes their value (`lib/select-value.ts`, shared with `ChoiceField`); passing it through blanked the saved values after a reload
- Saving applies the theme and writes the run defaults; a toast confirms, or warns when the browser blocked storage
- "Clear run defaults" resets every run field to "No default" (theme unchanged)
- On a dataset page, the run panel pre-selects saved fields and the guidance value for the rest, so "Start run" works untouched

## Edge Cases
- Storage blocked (private mode, quota): warning toast, theme still applied
- Corrupt or outdated stored values: ignored field by field

## UX States
- Loaded: two cards (Appearance, Run-form defaults) and the action bar

## Verification
- Test files: `apps/web/src/lib/run-defaults.test.ts`, `apps/web/src/lib/select-value.test.ts`, `apps/web/src/lib/dataset-schema.test.ts`, `apps/web/src/lib/settings-schema.test.ts`, `apps/web/src/lib/theme-preference.test.ts`
- Required cases: nothing saved, round trip, invalid stored values, schema rejects values the API refuses
- Focused verify command: `pnpm test:web`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when E2E prerequisites apply
- Pass criteria: tests green

## Related Docs
- [docs/app-workflows.md](../app-workflows.md)
- [docs/features/streaming-training.md](streaming-training.md)

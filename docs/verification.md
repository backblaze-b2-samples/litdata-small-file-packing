# Verification

## Offline

Install the locked environment, then run the same credential-free check as CI.

```bash
make setup
make verify
```

`make test` runs the offline pytest suite. It uses local fixtures and test doubles, with loopback HTTP for the storage transport tests. Some tests spawn workers. `make verify` adds Ruff, the dependency lock check and shell syntax checks. CI uses one job named **Verify (make verify)** and a separate dependency audit.

Relevant tests cover byte round trips, custom item layouts, index rejection, publish order after interruption, and scoped cleanup. The [documentation tests](../tests/repository/test_docs.py) check links, CLI references, walkthrough steps, and published text. The repository tests also check that GPU setup reaches the locked install and CUDA check without storage configuration.

## Against B2

Use an empty, dedicated root and the scoped B2 settings. Export the settings in the shell because live pytest disables local configuration loading. Run these tests serially. [B2 setup](setup-b2.md)

```bash
RUN_LIVE_B2_TESTS=1 .venv/bin/python -m pytest -q -m live tests/live/test_core_b2.py
```

For the BridgeData live suite, first fetch and prepare the default 12 shards by following the first two walkthrough steps. Point the live tests at the resulting step folders. The tests upload and pack their own dataset, check the full streaming read and camera export, count requests, and train and reload the stored checkpoint before cleanup. [Walkthrough](walkthrough.md)

```bash
BRIDGEDATA_STEPS_DIR="$PWD/.work/bridgedata/steps" RUN_LIVE_B2_TESTS=1 .venv/bin/python -m pytest -q -m live tests/live/test_bridgedata_b2.py
```

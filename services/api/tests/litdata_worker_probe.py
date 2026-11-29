"""Dataset used by test_litdata_roundtrip to read LitData's transport from inside a DataLoader worker.

A spawned worker gets the dataset by unpickling it, which imports this module and,
through it, `app.service.streaming`, the same import the production
`SensorStreamingDataset` triggers in its workers.
"""

import os

from app.service.streaming import SensorStreamingDataset


class TransportProbeDataset(SensorStreamingDataset):
    """`SensorStreamingDataset` that also reports, per item, the worker's obstore state and pid."""

    def __getitem__(self, idx):
        from litdata.streaming import downloader

        out = super().__getitem__(idx)
        out["obstore_usable"] = downloader.obstore_usable()
        out["worker_pid"] = os.getpid()
        return out

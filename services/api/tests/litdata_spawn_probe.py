"""Target for spawn-mode child processes in test_litdata_storage.

Imports only litdata at module level, like LitData's own `_upload_fn` child:
anything else the child holds arrives through the pickled arguments.
"""

import sys


def report_transport(storage_options: dict, results) -> None:
    from litdata.streaming import downloader

    results.put(
        {
            "obstore_usable": downloader.obstore_usable(),
            "app_module_loaded": "app.repo.litdata_storage" in sys.modules,
            "user_agent_extra": storage_options["config"].user_agent_extra,
        }
    )

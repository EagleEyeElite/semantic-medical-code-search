"""Which GPUs each embedding model gets.

Kept out of ``models`` deliberately: that module imports the GitLab registry
client and core-lib, neither of which is installed outside the image, so nothing
living there can be exercised by a unit test. This is arithmetic that decides
whether a deployment boots, so it is a pure function.

THE BUG THIS REPLACES. ``gpu_count`` was passed unchanged to every model, so it
meant "GPUs per model" when it was configured as "GPUs for this service". Five
models on five cards asked for twenty-five copies of a model, every card filled
to ~9.5 of 11.3 GiB, and whichever model loaded last died with "CUDA out of
memory. Tried to allocate 30.00 MiB. GPU 0 has 9.31 MiB free."

Nothing caught it because no deployment had ever served more than one model:
dev and stage each serve one, on one card, which is 1 x 1 = 1 either way.
"""

from __future__ import annotations


def devices_for(index: int, model_count: int, usable_gpus: int) -> list[str]:
    """The CUDA devices model ``index`` of ``model_count`` should load onto.

    Cards are dealt to models round-robin, so five models on five cards get one
    each — which is the point of having five of both. When there are more cards
    than models the remainder is dealt out the same way, so one model on four
    cards still shards four ways and a single-model deployment behaves exactly
    as it always has.

    Returns [] when there is nothing to divide, leaving the decision to core-lib:
    a CPU-only host, or a service that has been given no GPUs.
    """
    if usable_gpus <= 0 or model_count <= 0:
        return []
    if model_count == 1:
        return [f"cuda:{d}" for d in range(usable_gpus)]
    start = index % usable_gpus
    return [f"cuda:{d}" for d in range(start, usable_gpus, model_count)] or [f"cuda:{start}"]

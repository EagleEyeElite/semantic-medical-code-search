"""Which card a model goes on, and how many cards a set of models needs.

Pure arithmetic, kept out of ``models`` so it can be tested without torch,
NVML or the registry. Two questions:

* ``place``: given the cards' free memory and what a model needs, which card?
  The TIGHTEST fit that still leaves headroom -- so models pack onto the same
  card until it is full and the next card stays empty (and can be released,
  or need not be asked for). The alternative, the emptiest card, spreads five
  small models over five cards, which is exactly what a job holding five cards
  should not do when two would carry them.

* ``cards_needed``: given what every wanted model needs and a card's size, how
  many cards? First-fit-decreasing bin packing, which is the same greedy rule
  applied to an empty machine; the answer is what a caller asks SLURM for when
  the current job's cards are not enough.

A model's need is its weights plus the CUDA context of the worker process that
holds them (core-lib runs one per device). Before a model has been loaded once
the weights are estimated from the files on disk; after, the measured footprint
replaces the estimate. The estimate is deliberately not clever: too high costs
a card, too low costs an OOM, and only one of those is recoverable.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass

#: Bytes left free on a card after placing a model on it: activations, the
#: reranker's batches, and the difference between "estimated" and "measured".
#: Two GiB: one left stage's first card at 10.1 of 11 GiB with four models and
#: the reranker on it, which is a card one large batch away from an OOM.
HEADROOM_BYTES = 2 * 1024**3
#: A fresh CUDA context in a worker process, before any weights. Measured
#: as the difference between a model's footprint on the card and its weight
#: file (BioLORD: 1.24 GiB on the card, 1.04 GiB of safetensors): a quarter
#: of a GiB, not the 600 MiB counted before, which alone pushed a set that
#: fits one card onto two.
CONTEXT_BYTES = 256 * 1024**2

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")


@dataclass(frozen=True)
class Card:
    cuda_index: int
    free_bytes: int
    total_bytes: int


#: Directories under a model that hold the SAME weights in another format
#: (an OpenVINO or ONNX export beside the PyTorch files). Not on the card.
EXPORT_DIRS = frozenset({"openvino", "onnx", "openvino_model", "onnx_model"})


#: Bytes per parameter of the dtype a checkpoint declares in its config.
CHECKPOINT_DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}


def stored_dtype_bytes(model_path: str) -> int:
    """Bytes per parameter the files under ``model_path`` are stored in, from
    the checkpoint's own config; 4 (fp32) when it does not say."""
    with contextlib.suppress(Exception):
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
        stored = str(cfg.get("dtype") or cfg.get("torch_dtype"))
        return CHECKPOINT_DTYPE_BYTES.get(stored, 4)
    return 4


def estimate_weights_bytes(model_path: str) -> int:
    """What the weights under ``model_path`` take on the card, in fp32; 0 if
    none are found.

    ONE format's worth: a model directory often carries the same tensors
    twice: BioLORD ships `model.safetensors` and `pytorch_model.bin` (1.04
    GiB each), e5-small those two and an OpenVINO export. Summing every
    weight file counted BioLORD at 2.1 GiB and e5-small at three times its
    size, so the plan asked for a second card that the job then never filled
    (stage, 2026-09-07: two cards held, one used, the other empty).
    safetensors when present, else the PyTorch files; exports never.

    Scaled to fp32, because that is what every load here holds (core-lib's
    embedders by default, the reranker since it moved off fp16 -- see
    reranker.py, Pascal): a file stored in half precision is half of what
    lands on the card. e5-large-instruct ships fp16 safetensors of 1.07 GB
    and measured 2.24 GiB on stage's card (2026-09-16); the plan had it at
    1.29 GiB, a GiB under, and Qwen3-Reranker's bf16 file undercounted the
    fp32 reranker the same way.
    """
    by_format: dict[str, int] = {}
    for root, dirs, files in os.walk(model_path):
        dirs[:] = [d for d in dirs if d.lower() not in EXPORT_DIRS]
        for name in files:
            if name.endswith(WEIGHT_SUFFIXES):
                fmt = "safetensors" if name.endswith(".safetensors") else "torch"
                with contextlib.suppress(OSError):
                    by_format[fmt] = by_format.get(fmt, 0) + os.path.getsize(os.path.join(root, name))
    stored = by_format.get("safetensors") or by_format.get("torch") or 0
    return stored * 4 // stored_dtype_bytes(model_path)


def need_bytes(weights_bytes: int) -> int:
    """What a model costs a card: its weights and a worker's CUDA context.

    Not a working set per model: the 2 GiB HEADROOM kept free on every card
    is the budget for batches -- the reranker's (bounded, 16 pairs at 512
    tokens) and the embedders' -- and counting a working set per model on
    top of it asked for a second card that then sat empty (stage,
    2026-09-07: five tenants at 6.9 GiB on one card, the plan wanting two).
    The rule is Conrad's: fill the first card until 2 GiB are left, then the
    next; as few cards as the set needs.
    """
    return weights_bytes + CONTEXT_BYTES


def place(cards: list[Card], need: int) -> int | None:
    """The cuda_index to load onto, or None when no card has room.

    First fit: the lowest card that still takes the model with the headroom
    kept -- fill the first card, then the next, so a job holds as few cards
    as its set needs and gives the rest back. (The alternative, the emptiest
    card, was tried for a day and put back: how many cards a job needs is a
    plan question, and the plan counts a working set the size of the weights
    per model, so a card the plan calls full IS full; spreading only spent
    cards the plan had decided the job did not need.) The headroom is what
    keeps a full card from being an OOM: two GiB stay free on every card,
    for the batches of whatever sits on it.
    """
    for c in sorted(cards, key=lambda c: c.cuda_index):
        if c.free_bytes - HEADROOM_BYTES >= need:
            return c.cuda_index
    return None


def cards_needed(
    needs: list[int], card_total_bytes: int, reserved_on_first: int = 0
) -> int:
    """How many cards of ``card_total_bytes`` carry every need, packed greedily.

    ``reserved_on_first`` is what already lives on the first card whatever
    happens (the reranker), so it is counted before the first model is placed.
    A need larger than a whole card counts as one card of its own; the load
    will fail with a clear reason, which is better than a plan that pretends.
    """
    capacity = card_total_bytes - HEADROOM_BYTES
    bins: list[int] = [reserved_on_first] if reserved_on_first else []
    for need in sorted(needs, reverse=True):
        for i, used in enumerate(bins):
            if used + need <= capacity:
                bins[i] = used + need
                break
        else:
            bins.append(need)
    return max(len(bins), 1) if needs else (1 if reserved_on_first else 0)

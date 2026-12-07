"""Where a model goes, and how many cards a set needs -- pure arithmetic."""

from rerank.placement import (
    CONTEXT_BYTES,
    HEADROOM_BYTES,
    Card,
    cards_needed,
    need_bytes,
    place,
)

GiB = 1024**3


def card(i, free, total=11 * GiB):
    return Card(cuda_index=i, free_bytes=free, total_bytes=total)


def test_first_fit_fills_the_first_card_before_the_next():
    # Card 0 has a model already (7 GiB free); card 1 is empty. A 2 GiB model
    # goes on card 0: it fits with the headroom kept, and card 1 stays empty
    # so the job can give it back.
    assert place([card(0, 7 * GiB), card(1, 11 * GiB)], 2 * GiB) == 0
    # Until card 0 cannot take it with 2 GiB to spare: then card 1.
    assert place([card(0, 4 * GiB), card(1, 11 * GiB)], 2 * GiB + 1) == 1


def test_the_emptier_card_when_the_full_one_cannot_take_it():
    assert place([card(0, 2 * GiB), card(1, 11 * GiB)], 2 * GiB) == 1


def test_headroom_is_kept():
    # 4 GiB free minus 2 GiB headroom leaves 2 GiB: a 2 GiB model fits, a
    # 2 GiB + 1 byte one does not.
    assert place([card(0, 4 * GiB)], 2 * GiB) == 0
    assert place([card(0, 4 * GiB)], 2 * GiB + 1) is None


def test_no_room_anywhere_is_none():
    assert place([card(0, 1 * GiB), card(1, 2 * GiB)], 5 * GiB) is None


def test_cards_needed_is_first_fit_decreasing():
    # Four 2 GiB models on 11 GiB cards (9 GiB usable): four fit on one card.
    assert cards_needed([2 * GiB] * 4, 11 * GiB) == 1
    # Five do not (10 > 9); nor four beside a 1.5 GiB reranker (9.5 > 9).
    assert cards_needed([2 * GiB] * 5, 11 * GiB) == 2
    assert cards_needed([2 * GiB] * 4, 11 * GiB, reserved_on_first=int(1.5 * GiB)) == 2
    # Five 4 GiB models: two per card, three cards.
    assert cards_needed([4 * GiB] * 5, 11 * GiB) == 3


def test_cards_needed_edge_cases():
    assert cards_needed([], 11 * GiB) == 0
    assert cards_needed([], 11 * GiB, reserved_on_first=GiB) == 1
    # A model larger than a card still counts as a card; the load says why.
    assert cards_needed([20 * GiB], 11 * GiB) == 1


def test_need_is_the_weights_and_a_context_the_headroom_covers_the_batches():
    assert need_bytes(1000) == 1000 + CONTEXT_BYTES
    big = 4 * 1024**3
    assert need_bytes(big) == big + CONTEXT_BYTES



def test_the_estimate_counts_one_format_and_no_export(tmp_path):
    from rerank.placement import estimate_weights_bytes

    (tmp_path / "model.safetensors").write_bytes(b"x" * 1000)
    (tmp_path / "pytorch_model.bin").write_bytes(b"x" * 1000)
    (tmp_path / "openvino").mkdir()
    (tmp_path / "openvino" / "openvino_model.bin").write_bytes(b"x" * 1000)
    (tmp_path / "config.json").write_bytes(b"{}")
    # BioLORD's layout: the same tensors twice and an export -- one copy counts.
    assert estimate_weights_bytes(str(tmp_path)) == 1000

    torch_only = tmp_path / "sapbert"
    torch_only.mkdir()
    (torch_only / "pytorch_model.bin").write_bytes(b"x" * 500)
    assert estimate_weights_bytes(str(torch_only)) == 500
    assert estimate_weights_bytes(str(tmp_path / "missing")) == 0


def test_the_estimate_is_what_fp32_holds_not_what_the_file_holds(tmp_path):
    """e5-large-instruct ships fp16 safetensors (1.07 GB) and measured 2.24 GiB
    on stage's card; Qwen3-Reranker ships bf16 and is loaded in fp32. The
    file's size is half of what lands on the card for both."""
    from rerank.placement import estimate_weights_bytes

    for stored, factor in (("float16", 2), ("bfloat16", 2), ("float32", 1)):
        d = tmp_path / stored
        d.mkdir()
        (d / "model.safetensors").write_bytes(b"x" * 1000)
        (d / "config.json").write_text(f'{{"torch_dtype": "{stored}"}}')
        assert estimate_weights_bytes(str(d)) == 1000 * factor, stored
    # transformers 5 writes the key as "dtype"; a config that says nothing is fp32.
    d = tmp_path / "newkey"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"x" * 1000)
    (d / "config.json").write_text('{"dtype": "bfloat16"}')
    assert estimate_weights_bytes(str(d)) == 2000

"""How GPUs are dealt to embedding models.

The failure this prevents: gpu_count was passed unchanged to every model, so
five models on five cards asked for twenty-five copies, every card filled, and
the last model to load died of CUDA OOM while still being advertised as
available.
"""

from rerank.device_plan import devices_for


def test_five_models_on_five_cards_get_one_each():
    """The case that broke: 5 x 5 was 25 copies, and should be 5."""
    assigned = [devices_for(i, 5, 5) for i in range(5)]
    assert assigned == [["cuda:0"], ["cuda:1"], ["cuda:2"], ["cuda:3"], ["cuda:4"]]

    # Every card used once, no card twice: that is what makes five models fit.
    flat = [d for one in assigned for d in one]
    assert sorted(flat) == sorted(set(flat))
    assert len(flat) == 5


def test_one_model_still_takes_every_card():
    """Single-model deployments must behave exactly as they always have."""
    assert devices_for(0, 1, 4) == ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    assert devices_for(0, 1, 1) == ["cuda:0"]


def test_spare_cards_are_dealt_out_rather_than_idled():
    """Two models on five cards: the remainder goes round-robin, nothing sits idle."""
    a, b = devices_for(0, 2, 5), devices_for(1, 2, 5)
    assert a == ["cuda:0", "cuda:2", "cuda:4"]
    assert b == ["cuda:1", "cuda:3"]
    assert not set(a) & set(b)


def test_more_models_than_cards_still_assigns_every_model_one():
    """Seven models, two cards: each model gets a card, some share. Nobody gets none."""
    assigned = [devices_for(i, 7, 2) for i in range(7)]
    assert all(len(one) >= 1 for one in assigned)
    assert {d for one in assigned for d in one} == {"cuda:0", "cuda:1"}


def test_no_gpus_defers_to_core_lib():
    """A CPU-only host is not handed a device string it cannot honour."""
    assert devices_for(0, 3, 0) == []
    assert devices_for(0, 0, 4) == []

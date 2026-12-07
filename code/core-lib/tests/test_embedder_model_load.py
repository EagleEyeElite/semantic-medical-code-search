"""The model loader retries the one failure that is worth retrying, and no others.

The failure it exists for is real and was measured, not imagined: on 2026-09-03 the
deployed integration embed service served three of five models on the first attempt,
four on the second and all five on the third, raising

    NotImplementedError: Cannot copy out of meta tensor; no data!

every time it did not. A caller that gave up on the first attempt lost a model that
was about to work, for the life of the process, while /api/v1/retrievers went on
reporting it available.
"""

from __future__ import annotations

import pytest

from semsearch_embedding import embedder as E

META = ("Cannot copy out of meta tensor; no data! Please use "
        "torch.nn.Module.to_empty() instead of torch.nn.Module.to()")


class FakeModel:
    def __init__(self, path, device):
        self.path, self.device, self.evaled = path, device, False

    def eval(self):
        self.evaled = True


def _loader(fail_times: int, error: BaseException):
    """A SentenceTransformer stand-in that fails the first ``fail_times`` calls."""
    calls = {"n": 0}

    def make(path, device=None, model_kwargs=None):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise error
        return FakeModel(path, device)

    return make, calls


def test_a_model_that_loads_on_the_second_attempt_is_returned(monkeypatch):
    make, calls = _loader(1, NotImplementedError(META))
    monkeypatch.setattr(E, "SentenceTransformer", make)

    model = E._load_model("/models/sapbert", "cuda:3")

    assert calls["n"] == 2
    assert model.device == "cuda:3"
    assert model.evaled, "a retried model must still be put in eval mode"


def test_the_last_attempt_still_counts(monkeypatch):
    """Three attempts means three, not two and a spare."""
    make, calls = _loader(2, NotImplementedError(META))
    monkeypatch.setattr(E, "SentenceTransformer", make)

    assert E._load_model("/models/e5", "cuda:0") is not None
    assert calls["n"] == 3


def test_giving_up_names_the_model_the_device_and_the_count(monkeypatch):
    """The message has to be actionable: which model, which card, how many tries."""
    make, calls = _loader(99, NotImplementedError(META))
    monkeypatch.setattr(E, "SentenceTransformer", make)

    with pytest.raises(RuntimeError) as caught:
        E._load_model("/models/arctic", "cuda:6", attempts=3)

    assert calls["n"] == 3
    message = str(caught.value)
    assert "/models/arctic" in message
    assert "cuda:6" in message
    assert "3 attempts" in message
    assert isinstance(caught.value.__cause__, NotImplementedError)


def test_a_different_NotImplementedError_is_not_retried(monkeypatch):
    """Retrying a real incompatibility turns one clear failure into three slow ones."""
    make, calls = _loader(99, NotImplementedError("this architecture is unsupported"))
    monkeypatch.setattr(E, "SentenceTransformer", make)

    with pytest.raises(NotImplementedError, match="unsupported"):
        E._load_model("/models/whatever", "cpu")
    assert calls["n"] == 1


def test_an_ordinary_failure_is_not_retried(monkeypatch):
    """A missing checkpoint is not going to appear on the third look."""
    make, calls = _loader(99, FileNotFoundError("/models/gone"))
    monkeypatch.setattr(E, "SentenceTransformer", make)

    with pytest.raises(FileNotFoundError):
        E._load_model("/models/gone", "cpu")
    assert calls["n"] == 1


def test_a_first_attempt_success_costs_nothing_extra(monkeypatch):
    """The path every healthy load takes must be one call and no cache clearing."""
    make, calls = _loader(0, NotImplementedError(META))
    monkeypatch.setattr(E, "SentenceTransformer", make)
    monkeypatch.setattr(E.torch.cuda, "is_available",
                        lambda: pytest.fail("the healthy path must not touch CUDA"))

    assert E._load_model("/models/biolord", "cpu").evaled
    assert calls["n"] == 1


def test_a_token_limit_is_set_only_when_asked(monkeypatch):
    """None keeps the model's own limit (BioLORD's 64), so every existing vector
    stays as it was; a number overrides it, on whichever attempt loaded."""
    make, _ = _loader(1, NotImplementedError(META))
    monkeypatch.setattr(E, "SentenceTransformer", make)
    assert not hasattr(E._load_model("/models/biolord", "cpu"), "max_seq_length")

    make, _ = _loader(1, NotImplementedError(META))
    monkeypatch.setattr(E, "SentenceTransformer", make)
    assert E._load_model("/models/biolord", "cpu", max_seq_length=256).max_seq_length == 256


def test_the_wrapper_carries_its_token_limit_to_the_loader():
    assert E.EmbedderWrapper("/m", "m", gpu_count=0).max_seq_length is None
    assert E.EmbedderWrapper("/m", "m", gpu_count=0, max_seq_length=128).max_seq_length == 128

"""Two reranker protocols behind one interface (src/rerank/reranker.py).

The scoring protocol is not a preference: a cross-encoder scored with the Qwen
yes/no code, or the reverse, does not raise -- it returns numbers. So what is
worth testing is that the choice is made from the checkpoint and that the
cross-encoder path reads the head it is supposed to read.

No model is downloaded. The dispatch is tested against a stubbed AutoConfig,
and the scoring against a stub model, because the thing under test is this
file's logic and not transformers'.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rerank import reranker as rr  # noqa: E402
from rerank.schemas import RerankRequest  # noqa: E402


class _Config:
    def __init__(self, architectures):
        self.architectures = architectures


def _dispatch(monkeypatch, architectures):
    """load_reranker's choice, with construction stubbed out."""
    monkeypatch.setattr(rr.AutoConfig, "from_pretrained",
                        staticmethod(lambda *a, **k: _Config(architectures)))
    built = {}

    def stub(cls):
        def __init__(self, name):
            built["cls"] = cls
        return __init__

    for cls in (rr.QwenYesNoReranker, rr.CrossEncoderReranker):
        monkeypatch.setattr(cls, "__init__", stub(cls))
    rr.load_reranker("some/model")
    return built.get("cls")


def test_a_sequence_classification_checkpoint_gets_the_cross_encoder(monkeypatch):
    assert _dispatch(monkeypatch, ["XLMRobertaForSequenceClassification"]) is rr.CrossEncoderReranker


def test_a_causal_lm_checkpoint_gets_the_yes_no_protocol(monkeypatch):
    assert _dispatch(monkeypatch, ["Qwen3ForCausalLM"]) is rr.QwenYesNoReranker


def test_an_architecture_with_no_protocol_is_refused_rather_than_guessed(monkeypatch):
    monkeypatch.setattr(rr.AutoConfig, "from_pretrained",
                        staticmethod(lambda *a, **k: _Config(["T5ForConditionalGeneration"])))
    with pytest.raises(RuntimeError, match="neither a sequence-classification"):
        rr.load_reranker("some/model")


class _StubTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, queries, documents=None, **kw):
        self.calls.append((queries, documents))
        return _StubBatch(len(queries))


class _StubBatch(dict):
    def __init__(self, n):
        super().__init__(n=n)
        self.n = n

    def to(self, _device):
        return self


class _StubModel:
    """Returns one logit per pair, ascending, so the expected order is known."""

    def __init__(self, labels=1):
        self.device = torch.device("cpu")
        self.labels = labels

    def __call__(self, n, **kw):
        return type("Out", (), {"logits": torch.arange(float(n * self.labels)).reshape(n, self.labels)})


def _cross_encoder(labels=1):
    r = rr.CrossEncoderReranker.__new__(rr.CrossEncoderReranker)
    r.device = torch.device("cpu")
    r.model_name = "BAAI/bge-reranker-v2-m3"
    r.tokenizer = _StubTokenizer()
    r.model = _StubModel(labels)
    r.max_length = 512
    r.batch_size = 2
    return r


def test_the_cross_encoder_scores_a_bare_pair_with_no_instruction():
    r = _cross_encoder()
    scores = r.score_batch("Diabetes", ["Zuckerkrankheit", "Fraktur"])
    queries, documents = r.tokenizer.calls[0]
    # The query repeated against each document, and nothing else: these models
    # were trained on bare pairs, so a task string here would be off-distribution.
    assert queries == ["Diabetes", "Diabetes"]
    assert documents == ["Zuckerkrankheit", "Fraktur"]
    assert scores == pytest.approx([torch.sigmoid(torch.tensor(0.0)).item(),
                                    torch.sigmoid(torch.tensor(1.0)).item()])


def test_a_multi_label_head_is_refused_rather_than_ranked_on_a_column():
    with pytest.raises(RuntimeError, match="3-label classification head"):
        _cross_encoder(labels=3).score_batch("q", ["a", "b"])


def test_rerank_batches_and_returns_documents_best_first():
    r = _cross_encoder()
    items = r.rerank(RerankRequest(term="Diabetes",
                                   preliminaryResults=["a", "b", "c", "d", "e"]))
    # batch_size 2 over 5 documents: no batch larger than the bound placement
    # planned for, and the last one short rather than dropped.
    assert [len(q) for q, _ in r.tokenizer.calls] == [2, 2, 1]
    assert len(items) == 5
    assert [i.score for i in items] == sorted((i.score for i in items), reverse=True)

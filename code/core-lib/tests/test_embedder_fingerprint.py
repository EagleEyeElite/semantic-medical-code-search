from unittest.mock import patch, MagicMock
import re

import semsearch_embedding


@patch("semsearch_embedding.embedder.SentenceTransformer")
def test_fingerprint_format(mock_st_cls: MagicMock) -> None:
    """Fingerprint must be 'core-lib@<version>|<model_id>'."""
    embedder = semsearch_embedding.EmbedderWrapper(
        model_path="/fake/path/to/model",
        model_id="cambridgeltl-SapBERT@v1.0.0|some-project/-/packages/123",
        gpu_count=0,
    )

    fp = embedder.fingerprint
    assert re.match(r"^core-lib@[\d.]+\|.+$", fp), f"Unexpected format: {fp}"
    assert (
        fp
        == f"core-lib@{semsearch_embedding.__version__}"
           "|cambridgeltl-SapBERT@v1.0.0|some-project/-/packages/123"
    )


@patch("semsearch_embedding.embedder.SentenceTransformer")
def test_fingerprint_uses_model_id_not_path(mock_st_cls: MagicMock) -> None:
    """Fingerprint must reflect model_id, not the on-disk path."""
    embedder = semsearch_embedding.EmbedderWrapper(
        model_path="/some/cache/path",
        model_id="my-symbolic-id",
        gpu_count=0,
    )

    assert "my-symbolic-id" in embedder.fingerprint
    assert "/some/cache/path" not in embedder.fingerprint

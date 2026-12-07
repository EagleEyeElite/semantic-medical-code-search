"""Embedding request logic, factored out of ``main.py`` so it is testable.

``main.py`` loads its models at startup, which makes the module itself
untestable offline. Everything decision-shaped lives here instead and takes
the embedder as a plain argument -- the tests pass a stub.

There is one way to embed: ``embed_batch``, the terms as given (under a query
template when one is named). The translate-before-embed path (opus-mt-de-en,
``translate`` / ``source_lang``) was removed on 2026-11-10: search-service had
embedded every query untranslated for months, and the one caller left that
could translate read the untranslated vector anyway.

Embeddings are whatever ``EmbedderWrapper.embed`` returns -- gzip+base64
strings, one per input -- passed through untouched so the wire format stays
byte-compatible with what search-service already decodes. Provenance lives at
GET /version and in the index metadata, not on every response.
"""

from __future__ import annotations

from typing import Any, Optional


def render_terms(
    terms: list[str], template: Optional[str], system: Optional[str] = None
) -> list[str]:
    """The texts the model sees: ``terms`` under core-lib's query template.

    The same renderer lucene-index-builder renders the documents with
    (semsearch_embedding.render), so the two sides of a vector search come from
    one code base, pinned by the core-lib commit the caller already states.
    None is the terms as given. An unknown template is a KeyError, a template
    that names the code system without one known system a ValueError -- both a
    400 at the endpoint, never a silently different text.
    """
    if template is None:
        return terms
    from semsearch_embedding.render import render_query

    return render_query(template, terms, system)


def embed_batch(
    embedder: Any,
    terms: list[str],
    template: Optional[str] = None,
    system: Optional[str] = None,
) -> dict:
    """Many terms in one embedder call -- the whole point of the endpoint.

    ``EmbedderWrapper.embed`` batches internally (and shards across GPUs when
    ``EMBED_GPU_COUNT`` allows), so one call over N terms is the difference
    between N HTTP-plus-model round-trips and one.

    Columnar response: ``embeddings[i]`` belongs to ``terms[i]``.
    """
    rendered = render_terms(terms, template, system)
    extra = {} if template is None else {"template": template, "rendered": rendered}
    return {
        "terms": terms,
        **extra,
        "embeddings": embedder.embed(rendered),
    }

"""/events streams from the first moment, not once the embedders exist: a
load from the cache is over in seconds, and its measured progress is what
a watcher (slurm-proxy, which relays it) is there for."""

import asyncio
import json

from rerank import main


def test_the_stream_answers_before_the_embedders_exist(monkeypatch):
    monkeypatch.setattr(main, "embedders", None)
    # What a frame carries beside the startup; not this test's business.
    monkeypatch.setattr(main, "core_lib_info", lambda: {})
    monkeypatch.setattr(main, "get_gpus", lambda: {})

    async def first_frame():
        response = await main.model_events()
        body = response.body_iterator
        try:
            return await body.__anext__()
        finally:
            await body.aclose()

    chunk = asyncio.run(first_frame())
    frame = json.loads(chunk.removeprefix("data: "))
    assert frame["models"]["models"] == {}
    assert "status" in frame["readiness"]


def test_a_frame_names_every_query_template_with_its_text(monkeypatch):
    # The catalog's query templates come from here (search-service): the
    # page shows the text a query is embedded through, so it must be core-lib's.
    from semsearch_embedding.render import QUERY_TEMPLATES

    templates = main.query_templates()
    assert set(templates) == set(QUERY_TEMPLATES)
    assert templates["bare"] == "{text}"
    assert templates["arctic_query"] == "query: {text}"
    assert templates["e5_instruct"].endswith("\nQuery: {text}")
    json.dumps(templates)

from pydantic import BaseModel
from typing import List, Optional

class RerankRequest(BaseModel):
    term: str
    preliminaryResults: List[str]
    #: Which reranker, by bare registry name ("BAAI-bge-reranker-v2-m3") or by
    #: full spec. Omitted: the first of RERANK_MODELS. A job serves a SET since
    #: 2026-09-25, so which one answered is a property of the request -- that
    #: is what makes two rerankers comparable on one query without restarting
    #: the job between them.
    model: Optional[str] = None

class RerankedItem(BaseModel):
    doc: str
    score: float

class RerankResponse(BaseModel):
    rerankedResults: List[RerankedItem]
    #: Which reranker actually answered, as the full spec. Said back rather
    #: than assumed: a caller comparing two of them has two responses to tell
    #: apart, and a default it did not name is exactly the case where guessing
    #: goes wrong.
    model: Optional[str] = None
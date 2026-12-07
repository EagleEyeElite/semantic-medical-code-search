"""rerank-service: query embeddings and reranking on a GPU.

EVERY MODEL COMES FROM THE GITLAB MODEL REGISTRY. Not by convention -- the Hub
is switched off in this process, below, before transformers is imported
anywhere in it.

Why: what a model is has to be answerable. A registry package has an identity
(project, package_id, version) that gets stamped into what it produces, a
sha256 the cache is verified against, and a footprint.json beside the weights.
A HuggingFace id has none of that: "Helsinki-NLP/opus-mt-de-en" names whatever
that repository held, or whatever a node's Hub cache happened to keep,
and two jobs given the same id could load different weights and neither would
say so.

Until 2026-09-23 the reranker and the translator (removed since) were loaded that way while the
embedders came from the registry, so the same process resolved models two ways
and only one of them could be checked. There is one way now.
"""

import os

# Unconditional, not setdefault: an operator who sets these is asking for the
# thing this module exists to prevent. Offline mode still reads local files --
# every model is handed to transformers as a local path the registry resolved
# to -- it only refuses to fetch. So a model that was not published cannot be
# loaded by any path through this process, including a from_pretrained call in
# code nobody has read lately.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

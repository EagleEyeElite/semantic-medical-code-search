"""The first import of transformers, one thread at a time.

The startup loads run on a thread each (main._load_everything), and each
imports transformers on first use: the reranker (reranker.py) and the
embedders (core-lib's embedder.py, through
sentence-transformers, when models.make_embedder builds the wrapper in this
process). transformers' lazy package is not safe to initialise from two threads
at once: whichever thread loses gets

    ImportError: cannot import name 'AutoConfig' from 'transformers'

-- and its startup step fails. Seen on the local stack (2026-10-25, with the
translator then loaded beside them: "startup step translator failed", then
fine on a restart), and reproduced in a bare interpreter: two threads whose first
``from transformers import ...`` start 0.5 or 1 s apart failed, one or the
other; 1.5 s apart or more, never.

``_own_load_lock`` in main.py does not cover it: it serialises the rerankers'
construction, but the embedders' import is outside it, and
holding that lock for the embedders would serialise their loads too. This lock
is held only for the import statement, so the downloads before it and the loads
after it still overlap, and once the first import is done the next ones only
read sys.modules.
"""

import threading

LOCK = threading.Lock()

FROM docker.io/python:3.13-slim

###########################
# Image metadata - START
###########################
STOPSIGNAL SIGTERM

ARG USERID=10000
ARG GROUPID=10000

ARG COMMIT_HASH
ARG VERSION
LABEL org.opencontainers.image.title="rerank-service" \
      org.opencontainers.image.revision=$COMMIT_HASH \
      org.opencontainers.image.version=$VERSION
###########################
# Image metadata - END
###########################

# git: uv installs core-lib + gitlab-registry-lib from GitLab.
# g++/gcc/make: JPype1 (transitive via core-lib) compiles its native
# extension when no wheel matches.
#
# BuildKit apt cache: the Debian base image ships an apt.conf.d snippet
# that wipes the cache after install — remove it so only new .debs are
# downloaded on rebuild (same pattern as lucene-index-builder).
RUN rm -f /etc/apt/apt.conf.d/docker-clean && \
    echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' \
        > /etc/apt/apt.conf.d/keep-cache
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        g++ \
        gcc \
        git \
        make

# Default registry URL so gitlab-registry-lib resolves the models
# without GITLAB_URL plumbed in — CI_SERVER_URL/GITLAB_URL still override
# at runtime.
ENV GITLAB_URL=https://gitlab.example.org

RUN groupadd -g $GROUPID appuser && \
    useradd -u $USERID -g $GROUPID -m appuser

WORKDIR /usr/src/app

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install uv

# ── Python dependencies (heavy public deps cached, private deps after) ──
COPY --chown=$USERID:$GROUPID pyproject.toml uv.lock ./

# Install all deps EXCEPT the private ones (PyTorch/CUDA — fully
# cacheable, no auth needed). Strip core-lib + gitlab-registry-lib from
# [project.dependencies] and [tool.uv.sources] so uv skips them.
# UV_LINK_MODE=copy: hardlinks into a BuildKit cache mount break when the
# mount is released.
#
# UV_COMPILE_BYTECODE=1: write .pyc at build time. uv does not by default,
# and the image root is read-only when it runs (OpenShift, and the SIF on
# the cluster), so every interpreter start -- the service AND every model
# worker core-lib spawns -- recompiled the ~3500 torch/transformers modules
# from source. Measured on gpu-node-1: torch+transformers+sentence_transformers
# import in 17-19 s without bytecode, 5 s with it; that was most of the
# "loading" gap on /system and most of the 15 s every model took to load.
ENV UV_COMPILE_BYTECODE=1
RUN --mount=type=cache,target=/root/.cache/uv \
    sed -i '/"core-lib",/d; /^core-lib/d; /"gitlab-registry-lib",/d; /^gitlab-registry-lib/d' pyproject.toml && \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/usr/local/share/uv/python uv sync --no-dev

# Private GitLab deps. Commit pins live in the RUN text so BuildKit
# invalidates on deliberate bumps; the token rides in via
# --mount=type=secret so the layer hash is stable across token rotations.
# The core-lib pin, and the only place this hash appears. No matching ENV:
# /version reports the commit by asking core-lib, which reads it out of its own
# install metadata (PEP 610 direct_url.json, written by uv with the commit it
# actually resolved) rather than from the environment, which could name a
# different one.
# Moves TOGETHER with the index pin: search-service refuses to combine an
# index and an embed service of different core-libs (the vectors would come
# out of different code), so this is bumped in the same change as
# values/<env>.yaml index.version, after that index is published. 5f05d78
# (workers trim their allocator cache) is what lucene-index
# 2026.09.06-3d1dfc06 was built with. Moving this alone took stage down
# with HTTP 500 on every search (2026-09-06 17:30).
ARG CORE_LIB_COMMIT=a7f3b7e
# 6a3fff6: the model cache is verified and bounded. A hit is checked against
# the package id the registry resolves now (a re-upload of the same name and
# version used to be served from the old bytes) and the files' sizes; a
# download against the registry's sha256; the cache evicts least-recently-used
# past GITLAB_REGISTRY_CACHE_MAX_BYTES (100 GiB). One listing call per model
# resolve, beside a multi-GB read.
# 3b2dc58 (0.5.1): ModelRef.sha256, one digest over every file of the upload,
# which /version and /models publish per model. The same commit as uv.lock --
# tests/test_image_pins.py holds the two together: 1c9962b2 bumped the lock
# alone, the tests passed against the lock, and the image crashed at the
# first model it resolved (sweep 583295).
# d2f2c87: a pinned model (MODEL_PINS, rerank/pins.py) comes from the cache
# without asking the registry when the copy is the pinned upload; anything
# fetched is held to the pin. ModelRef.source says which.
# 3732173: an entry without a manifest is downloaded again, not adopted.
# 322873a: no cache fallback for an unpinned model (this service has none).
# 7025df5: progress=(done_bytes, total_bytes) while a model downloads.
ARG GITLAB_REGISTRY_LIB_COMMIT=42dfcd5
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=secret,id=gitlab_token \
    set -eu; \
    TOKEN="$(cat /run/secrets/gitlab_token)"; \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/usr/local/share/uv/python \
    uv pip install --python .venv/bin/python \
    "core-lib @ git+https://gitlab-ci-token:${TOKEN}@gitlab.example.org/semantic-search/deployment/core-lib.git@${CORE_LIB_COMMIT}" \
    "gitlab-registry-lib @ git+https://gitlab-ci-token:${TOKEN}@gitlab.example.org/example/gitlab-registry-lib.git@${GITLAB_REGISTRY_LIB_COMMIT}"

# Which commit of THIS repository the image holds. A process cannot read the
# git tree it came from, so the pipeline passes it (build-image, forwarded by
# name through slurm-build) and /version and every pushed status frame report
# it as service.commit, beside core-lib's. Unset it reports null, which is the
# honest answer for an image someone built by hand.
ARG RERANK_SERVICE_COMMIT=""
ENV RERANK_SERVICE_COMMIT=$RERANK_SERVICE_COMMIT

# ── Application code (changes most frequently, so last) ──
COPY --chown=$USERID:$GROUPID src/rerank ./rerank
# The service's own modules too; uv only compiles what it installs.
RUN .venv/bin/python -m compileall -q rerank

RUN mkdir -p /.cache/uv && chown -R $USERID:$GROUPID /.cache

USER $USERID:$GROUPID

EXPOSE 8090

# slurm-proxy's .sub appends --host/--port to whatever a profile registers; this
# default serves local runs.
#
# rerank.serve, not uvicorn. uvicorn implements no HTTP/2 at any version, which
# made this service the reason nothing on the system could speak it: a client
# asking for h2c was refused on every request, and the search-service had to be
# pinned to 1.1 to keep this log readable. The launcher runs the same app on
# hypercorn -- HTTP/1.1, h2c by upgrade and h2c by prior knowledge on the one
# plain port -- and accepts uvicorn's --host/--port spelling so the shared
# submit template needs no change. See src/rerank/serve.py.
CMD ["/usr/src/app/.venv/bin/python", "-m", "rerank.serve", "--host", "0.0.0.0", "--port", "8090"]

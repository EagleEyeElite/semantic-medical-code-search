# ─── Stage 1: build semsearch-core (Maven Central only, no auth required) ──────
# The core-lib commit, pinned ONCE for every stage below.
#
# Declared before the first FROM so each stage can re-declare a bare
# `ARG CORE_LIB_COMMIT` and inherit this value -- the alternative is the same
# hash written out in every stage, which is how two of them drifted apart.
#
# There is deliberately no matching ENV. The build has to RECORD which core-lib
# produced its vectors, and core-lib answers that from its own install metadata
# (PEP 610 direct_url.json, written by uv with the commit it resolved) rather
# than from the environment. That is both harder to get wrong -- an env var can
# name one commit while another is installed -- and the reason this line is the
# only place the hash appears.
#
# The ENV that used to be here read `ENV CORE_LIB_COMMIT=${CORE_LIB_COMMIT}`,
# which is correct for the image config and wrong for this project: the overlay
# run path builds its environment by PARSING this Dockerfile as text, with no
# ARG substitution, so the job received the literal "${CORE_LIB_COMMIT}" and
# stamped it into a published index.
# Bumped from 855e9fc, which is required rather than opportunistic: main.py now
# calls EmbedderWrapper.embed_many(), which does not exist at 855e9fc, so the
# build would fail on the old pin.
#
# It carries three of core-lib's own commits along with the embedding work, since
# the builder was four behind. Two are docs; the third, ff87b10, removes the
# environment fallback for the core-lib commit -- fine here, because CI installs
# core-lib from git and PEP 610 vcs_info is present.
#
# NOTE FOR PUBLISHING: an index built from this pin records core_lib.commit
# 50fecc6, and search-service's EmbeddingVersionChecker compares that against
# what the EMBED SERVICE reports at GET /version -- it refuses to start on a
# mismatch. rerank-service is still pinned at 855e9fc, so it has to be bumped
# before an index built here is published and deployed. build-and-run only
# produces an artifact, so merging this changes nothing until PUBLISH_INDEX=true.
ARG CORE_LIB_COMMIT=a7f3b7e

FROM docker.io/maven:3.9-eclipse-temurin-21 AS core-lib-builder

RUN rm -f /etc/apt/apt.conf.d/docker-clean && \
    echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' \
        > /etc/apt/apt.conf.d/keep-cache
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends git

# Pin the core-lib commit in this layer's RUN text so BuildKit caches
# the git clone + checkout on the pin (kept in sync with the Python
# install below). Token comes in via --mount=type=secret, which never
# contributes to the layer hash — so a token rotation does not
# invalidate the cache.
ARG CORE_LIB_COMMIT
RUN --mount=type=secret,id=gitlab_token \
    set -eu; \
    URL="https://gitlab.example.org/semantic-search/deployment/core-lib.git"; \
    if [ -s /run/secrets/gitlab_token ]; then \
        TOKEN="$(cat /run/secrets/gitlab_token)"; \
        URL="https://gitlab-ci-token:${TOKEN}@gitlab.example.org/semantic-search/deployment/core-lib.git"; \
    fi; \
    git clone "$URL" /tmp/core-lib && \
    cd /tmp/core-lib && git checkout "$CORE_LIB_COMMIT"

RUN mvn -f /tmp/core-lib/java-module/pom.xml install \
        -Dmaven.repo.local=/m2 -q


# ─── Stage 2: build fat JARs ────────────────────────────────────────────────────
FROM docker.io/maven:3.9-eclipse-temurin-21 AS java-builder

WORKDIR /build

# Seed the local repo with semsearch-core from Stage 1
COPY --from=core-lib-builder /m2 /m2

COPY shared-model ./shared-model
COPY java ./java
COPY indexer ./indexer

# Every dependency comes from Maven Central, except semsearch-core (Stage 1).
RUN mvn -f shared-model/pom.xml install -Dmaven.repo.local=/m2 -DskipTests -q && \
    mvn -f java/pom.xml clean package -Dmaven.repo.local=/m2 -DskipTests -q && \
    mvn -f indexer/pom.xml clean package -Dmaven.repo.local=/m2 -DskipTests -q


# ─── Stage 3: final application image ──────────────────────────────────────────
FROM docker.io/python:3.14-slim

###########################
# Image metadata - START
###########################
STOPSIGNAL SIGTERM

ARG USERID=10000
ARG GROUPID=10000

ARG COMMIT_HASH
ARG VERSION
LABEL org.opencontainers.image.title="index-builder" \
      org.opencontainers.image.revision=$COMMIT_HASH \
      org.opencontainers.image.version=$VERSION
###########################
# Image metadata - END
###########################

# Runtime dependencies:
# - openjdk-21-jdk: JVM for JPype
# - g++/gcc/make: compile JPype1 native extension during uv sync
# - git: uv fetches Python core-lib from GitLab
# - curl: download FHIR input from package registry
#
# BuildKit apt cache: the Debian base image ships an apt.conf.d snippet
# that runs `apt-get clean` via DPkg::Post-Invoke, which wipes the cache
# mount as soon as the install finishes. Remove it, then mount apt's
# state dirs as a cache so only new .deb files are downloaded on rebuild.
RUN rm -f /etc/apt/apt.conf.d/docker-clean && \
    echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' \
        > /etc/apt/apt.conf.d/keep-cache
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        g++ \
        gcc \
        make \
        openjdk-21-jdk \
        git \
        curl \
        pigz

ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64

# Default registry URL so gitlab-registry-lib resolves models without
# needing GITLAB_URL plumbed in — CI_SERVER_URL still overrides at
# runtime when running in GitLab CI.
ENV GITLAB_URL=https://gitlab.example.org

RUN groupadd -g $GROUPID appuser && \
    useradd -u $USERID -g $GROUPID -m appuser

WORKDIR /usr/src/app

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install uv

# ── Python dependencies (split: heavy public deps cached, lightweight private dep fast) ──
COPY --chown=$USERID:$GROUPID pyproject.toml uv.lock ./

# Install all deps EXCEPT core-lib (PyTorch/CUDA ~5min — fully cacheable, no git auth needed).
# Strip core-lib from both [project.dependencies] and [tool.uv.sources] so uv skips it.
#
# UV_LINK_MODE=copy is required whenever /root/.cache/uv is a BuildKit
# cache mount: uv's default hardlink strategy would leave .venv pointing
# into the cache mount, and those links break the moment the mount is
# released. With copy the venv owns its own bytes.
#
# UV_COMPILE_BYTECODE=1: write .pyc at build time. uv does not by default,
# and the image root is read-only when it runs, so every interpreter start
# recompiled every torch/transformers module from source: measured on gpu-node-1,
# importing torch+transformers takes 17-19 s without bytecode and 5 s with.
ENV UV_COMPILE_BYTECODE=1
RUN --mount=type=cache,target=/root/.cache/uv \
    sed -i '/"core-lib",/d; /^core-lib/d; /"gitlab-registry-lib",/d; /^gitlab-registry-lib/d' pyproject.toml && \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/usr/local/share/uv/python uv sync --no-dev

# Install private GitLab deps (core-lib + gitlab-registry-lib). Commit
# pins live in the RUN text so BuildKit invalidates on deliberate bumps;
# the token rides in via --mount=type=secret so the layer hash is stable
# across CI job token rotations.
ARG CORE_LIB_COMMIT
# 3b2dc58 (0.5.1): ModelRef.sha256 -- index-metadata.json records it per model.
# The same commit as uv.lock; tests/test_image_pins.py holds the two together
# (this pin had stayed at 2b7b862 through two lock bumps).
# d2f2c87: ModelRef.source; uploads carry only the files a load reads.
# 3732173: an entry without a manifest is downloaded again, not adopted.
# 322873a: no cache fallback for an unpinned model; 7025df5: download progress.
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

# ── JARs after Python deps so java-builder changes don't break the heavy uv sync cache ──
COPY --from=java-builder --chown=$USERID:$GROUPID /build/java/target/java.jar ./java.jar
COPY --from=java-builder --chown=$USERID:$GROUPID /build/indexer/target/indexer.jar ./indexer.jar

# ── Application code (changes most frequently, so near the end) ──
COPY --chown=$USERID:$GROUPID src/lucene_index_builder ./lucene_index_builder
# The package's own modules too; uv only compiles what it installs.
RUN .venv/bin/python -m compileall -q lucene_index_builder

# Which commit of THIS repo built the index. Written to a file, not an ENV,
# because the overlay-run path derives the runtime environment by parsing this
# Dockerfile as text: `ENV X=${Y}` reaches the job as the literal "${Y}", which
# is how a published index once recorded "${CORE_LIB_COMMIT}" as its core-lib.
# A RUN is ordinary shell, so the expansion is real.
#
# CI_COMMIT_SHA is forwarded as a build arg by BUILDKIT_BUILD_ARGS in
# .gitlab-ci.yml; outside CI it is empty and the build says so rather than
# recording a commit it cannot know.
ARG CI_COMMIT_SHA=
RUN printf '%s' "${CI_COMMIT_SHA}" > /usr/src/app/.builder-commit

RUN mkdir -p /.cache/uv java-generated-csv python-embedded-csv lucene-index output temp-extract && \
    chown -R $USERID:$GROUPID /.cache java-generated-csv python-embedded-csv lucene-index output temp-extract

# ── FHIR input data ──
# The terminologies this index is built from, each pulled from this project's
# generic package registry at its own BfArM version. This list IS the manifest:
# adding or dropping a terminology, or bumping one to a new BfArM release, is a
# one-line diff here and nowhere else.
#
# Names and versions are BfArM's own (see docs/bfarm-packages.md),
# so nothing here is an invented label that later needs explaining. Publish a new
# release to your package registry, then change its line.
#
# Deliberately NOT set from .gitlab-ci.yml: two jobs build this image
# (build-and-run and push), and a value living in one job's variables block
# silently reverts to the default in the other -- which is how the published
# image once carried a different input set than the published index.
#
# This RUN's text is also the layer cache key: change the list and the layer
# re-solves, leave it and every rebuild is a cache hit. The token rides in via
# --mount=type=secret so the cache keys on the package list, not the rotating
# CI_JOB_TOKEN.
# Terminology packages, pinned name/version/sha256 and verified after download.
#
# The hash is not belt-and-braces. A GitLab generic package version is NOT
# immutable: uploading a different file under the same name and version succeeds
# and replaces what the old one served -- tested, both uploads returned 201 and
# the download then returned the new bytes. So name+version identifies a slot,
# not a specific set of bytes, and an index built from a replaced package would
# record its new hash and look perfectly consistent.
#
# This is the same problem package_id solves for registry models, where the id
# changes on re-upload. Generic packages have no equivalent, so the bytes are
# pinned directly.
#
# The pins came from the packages as published, and match what index
# 2026.08.19-2c16059f recorded as input_sha256 for each. To move a terminology
# to a new release, change version AND hash together.
ARG PACKAGE_REGISTRY=https://gitlab.example.org/api/v4/projects/12618/packages/generic
RUN --mount=type=secret,id=gitlab_token \
    set -eu; \
    TOKEN="$(cat /run/secrets/gitlab_token)"; \
    mkdir -p input; \
    for pkg in \
        bfarm.terminologien.icd10gm/2026.0.0/f4f25cd3b68e75413c100270bba8104032f5edbcfeeb36a78c8f86e452b28c0e \
        bfarm.terminologien.icd10who/2019.0.0/6295ef104f8207aced376b1eb605567a4f700b703cc58fa3cd74c07945132a70 \
        bfarm.terminologien.icdo3/2019.0.0/affabf2c7760b89965cf3e5d02de50ba1084512139830d1d2a4e57958a47175b \
        bfarm.terminologien.icf/2005.0.0/5c830d7ed35355876bfe04d9d87dadcf9dd98e849e00b33db4efb43b43cc55ea \
        bfarm.terminologien.ops/2026.0.0/01801cc5cb10d957047c7bf5f29659bccc418c3793bd5dbb422b167dca6a86e3 \
        bfarm.terminologien.orphacodes/2025.0.0/b9ee873dedc2e168e8c89a47cd76c9a265ca4bd1900f1b029d1604a8d625ebd3 \
    ; do \
        name="${pkg%%/*}"; rest="${pkg#*/}"; \
        version="${rest%%/*}"; want="${rest##*/}"; \
        file="input/${name}-${version}.tgz"; \
        curl --fail --silent --show-error \
            --header "JOB-TOKEN: ${TOKEN}" \
            --output "$file" \
            "${PACKAGE_REGISTRY}/${name}/${version}/${name}-${version}.tgz"; \
        got="$(sha256sum "$file" | cut -d" " -f1)"; \
        if [ "$got" != "$want" ]; then \
            echo "ERROR: ${name}/${version} is not the package this image expects." >&2; \
            echo "  expected sha256 $want" >&2; \
            echo "  got      sha256 $got" >&2; \
            echo "A generic package version is not immutable -- the same name and version can be" >&2; \
            echo "re-uploaded with different bytes. Either the package was replaced, or this pin" >&2; \
            echo "is stale. Check which, then update the pin deliberately." >&2; \
            exit 1; \
        fi; \
    done; \
    chown -R $USERID:$GROUPID input

# SNOMED CT and LOINC, from a snapshot published by hand with
# the snapshot publishing step, so they arrive the same way the six packages
# above do instead of being expanded out of a live termzilla during the build.
#
# Pinned, like the packages above: the index build reads this and contacts no
# terminology server. Mint a new one with the snapshot publishing step and
# bump this line -- that bump is the whole act of moving to a new edition, and
# it is in the image hash, so the published image and the published index cannot
# disagree about which terminology data went in.
#
# It belongs here rather than in .gitlab-ci.yml for the same reason as the
# package list above and --extra-models below: two jobs build this image, and a
# value living in one job's variables block silently reverts in the other.
#
# 2026.10.25-snomed20260515-loinc2.82-orpha2025-en (0.2.8): the English
# terminologies beside the German ones -- snomed-ct-en, loinc-en and
# orphacodes-en (Orphanet's 2025 nomenclature pack, CC BY 4.0, NOTICE.txt).
# snomed-ct.csv and loinc.csv are 2026.08.18's byte for byte
# (--from-snapshot), so the German documents are unchanged.
#
# 2026.11.01-snomed20260515-loinc2.82-orpha2025-en: orphacodes-en.csv gains
# the conceptSynonyms column (orphanet_source, from the same 2025 pack, sha256
# 200a2193...), so English ORPHA rows carry synonyms for the *_syn templates;
# 0 rows differ outside that column. The other four CSVs are 2026.10.25's
# byte for byte (the snapshot publishing step --from-snapshot --refresh orphacodes-en).
ARG TERMINOLOGY_SNAPSHOT=2026.11.01-snomed20260515-loinc2.82-orpha2025-en
RUN --mount=type=secret,id=gitlab_token \
    set -eu; \
    TOKEN="$(cat /run/secrets/gitlab_token)"; \
    mkdir -p input/terminology; \
    curl --fail --silent --show-error \
        --header "JOB-TOKEN: ${TOKEN}" \
        --output /tmp/terminology-snapshot.tar.gz \
        "${PACKAGE_REGISTRY}/terminology-snapshot/${TERMINOLOGY_SNAPSHOT}/terminology-snapshot-${TERMINOLOGY_SNAPSHOT}.tar.gz"; \
    tar -xzf /tmp/terminology-snapshot.tar.gz -C input/terminology; \
    rm -f /tmp/terminology-snapshot.tar.gz; \
    chown -R $USERID:$GROUPID input/terminology; \
    echo "baked terminology snapshot ${TERMINOLOGY_SNAPSHOT}"

ENV SSB_TERMINOLOGY_SNAPSHOT=/usr/src/app/input/terminology

USER $USERID:$GROUPID

# The build definition, and the only place it lives.
#
# The embedding-input variants: the bare-label fields are what the retrieval
# benchmark queries (and what quantifies the enrichment template); the templated
# default field stays byte-compatible for search-service. label (0.2.9) is the
# document side of core-lib's "best" profile for e5 and Arctic (text | system),
# the frontend's default; without it the index cannot serve "best" for them
# (templates.profiles lists a model under a profile only when its field exists).
# It adds one field per model, ~+12 GB, hence the 120Gi claims.
#
# --extra-models is the embedding-model manifest. Every name here becomes one
# `embedding.<name>.<variant>` vector field per variant, queryable through
# search-service as its own retriever. --model (SapBERT) stays models[0] and so
# keeps filling the legacy `embedding` field; these are added alongside it.
#
# Versions are pinned rather than left to --model-version, so this list says
# exactly what it builds without a second lookup.
#
# Deliberately NOT set from .gitlab-ci.yml, for the same reason as the
# terminology list above: two jobs build this image (build-and-run and push),
# and a value living in one job's variables block silently reverts to the
# default in the other. Here it is part of the image config, so the published
# image and the published index cannot disagree about which models went in.
# The three models the index carries. SapBERT and multilingual-e5-small were
# dropped on 2026-09-23: over the 133 rows of run 2026.09.23-cfcbca9d, removing
# e5-small costs 0.0000 nDCG@10 on every dataset (it never won one and never
# came within reach of the winner), and SapBERT 0.0010 on one. They cost 13.5
# minutes of embedding per build and 40 of the sweep's 133 rows.
#
# --model is simply models[0]. It carries NO special meaning: every column is
# embedding.<model>.<variant>, including this one's, and the plain "embedding"
# column that used to make the first model the index's own has not existed
# since the fields were named (see process_all_embeddings). An earlier version
# of this comment said the first model fills a legacy field and that
# /api/v1/index/ann-recall gates on it -- both were read out of docstrings
# that the code had already outgrown, and neither is true.
#
# @1.0.1, all three (2026-10-16): the same weights as 1.0.0, uploaded again
# with only the files a PyTorch load reads (gitlab-registry-lib d2f2c87) --
# 11.7 GB of the three's 16.2 had been ONNX exports and a pickled copy. Their
# embeddings were checked bit-identical before the upload. A new upload is a
# new identity, so the index is rebuilt with them.
# The model set. HNSW graph density is NOT here: it is HNSW_MAX_CONN and
# HNSW_BEAM_WIDTH in main.py, with the measurement that decided them, so a build
# started any other way gets the same graph this one does. It was flags on this
# line for one afternoon, which is exactly how a CI build and a local build come
# out different.
CMD ["/usr/src/app/.venv/bin/python", "-m", "lucene_index_builder.main", \
     "--root", "/usr/src/app", \
     "--variants", "templated", "bare", "label", \
     "--model", "FremyCompany-BioLORD-2023-M@1.0.1", \
     "--extra-models", \
     "intfloat-multilingual-e5-large-instruct@1.0.1", \
     "Snowflake-snowflake-arctic-embed-l-v2.0@1.0.1"]

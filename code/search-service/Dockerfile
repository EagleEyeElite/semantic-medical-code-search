# The core-lib this service is built against. ONE line, read by CI's pin
# check (sed '^ARG CORE_LIB_COMMIT=') and by the two stages below.
ARG CORE_LIB_COMMIT=a7f3b7e

# ─── Stage 1: build semsearch-core (cloned from core-lib, pinned commit) ───────
FROM docker.io/maven:3.9-eclipse-temurin-21 AS core-lib-builder

RUN rm -f /etc/apt/apt.conf.d/docker-clean && \
    echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' \
        > /etc/apt/apt.conf.d/keep-cache
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends git

# Pin the core-lib commit in this layer's RUN text so BuildKit caches the
# clone on the pin. The token rides in via --mount=type=secret, which never
# contributes to the layer hash — a token rotation does not bust the cache.
# Declared above the first FROM (the pin) and imported here and in the
# runtime stage, which reports it.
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


# ─── Stage 2: build the Spring Boot jar ────────────────────────────────────────
FROM docker.io/maven:3.9-eclipse-temurin-21 AS app-builder

WORKDIR /build

# Seed the local repo with semsearch-core from Stage 1
COPY --from=core-lib-builder /m2 /m2

# No settings.xml: every dependency comes from Maven Central except
# semsearch-core, which Stage 1 installed into /m2. A private maven
# registry was only ever needed for profile-loader-schemas,
# which left with the converter tree.
COPY pom.xml lombok.config ./
COPY src ./src

RUN mvn package -Dmaven.repo.local=/m2 -DskipTests -q && \
    cp target/semantic-search-backend-*.jar app.jar


# ─── Stage 3: runtime ──────────────────────────────────────────────────────────
FROM docker.io/eclipse-temurin:21-jre

ARG USERID=10000
ARG GROUPID=10000

# openssh-client: the slurm-proxy-tunnel sidecar reuses this image for its
# `ssh -L` to the SLURM login node (same pattern as openshift-with-gpu-starter).
RUN apt-get update && apt-get install -y --no-install-recommends \
        openssh-client && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd -g $GROUPID appuser && \
    useradd -u $USERID -g $GROUPID -m appuser

WORKDIR /usr/src/app

COPY --from=app-builder --chown=$USERID:$GROUPID /build/app.jar ./app.jar

USER $USERID:$GROUPID

EXPOSE 8080

# The deployment must inject LUCENE_INDEX_DIR (pointing at an extracted
# lucene-index: index/ + index-metadata.json) and EMBED_GENERATION_URL
# (the rerank service).
# --add-modules jdk.incubator.vector turns on Lucene's SIMD path. Without it
# every vector distance runs scalar: PanamaVectorizationProvider stays off and
# the log says "Java vector incubator module is not readable". Measured on a
# 300k-doc, 1024-dim index, 200 exhaustive queries warmed: 0.98s -> 0.84s.
# Verified present in eclipse-temurin:21-jre (its release manifest lists
# jdk.incubator.vector) -- the flag aborts startup on a runtime that lacks it,
# so a base image change must re-check that.
#
# --enable-native-access=ALL-UNNAMED is for MMapDirectory's use of the foreign
# memory API; without it every start logs a restricted-method warning.
# Which commit of THIS repository produced the jar. A build cannot read the git
# tree it came from, so the pipeline passes it and the service reports it at
# GET /api/v1/version and inside GET /api/v1/index. Unset it reports null,
# which is the honest answer for an image someone built by hand — and is itself
# a useful answer to "why is this behaving oddly".
ARG SEARCH_SERVICE_COMMIT=""
ENV SSB_COMMIT=$SEARCH_SERVICE_COMMIT
# And the core-lib it was compiled against, reported beside the commit
# (GET /api/v1/version, service.core_lib): the pin above, not the index's.
ARG CORE_LIB_COMMIT
ENV SSB_CORE_LIB_COMMIT=$CORE_LIB_COMMIT

ENTRYPOINT ["java", "--add-modules", "jdk.incubator.vector", \
            "--enable-native-access=ALL-UNNAMED", "-jar", "app.jar"]

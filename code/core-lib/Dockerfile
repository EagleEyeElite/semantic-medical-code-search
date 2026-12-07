FROM python:3.14-slim

# Install Java and Maven for Java integration
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    openjdk-21-jdk-headless \
    maven && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

###########################
# Image metadata - START
###########################
# The STOPSIGNAL instruction sets the system call signal that will be sent to the container to exit
# SIGTERM = 15 - https://de.wikipedia.org/wiki/Signal_(Unix)
STOPSIGNAL SIGTERM

# Default USERID and GROUPID
ARG USERID=10000
ARG GROUPID=10000

# TODO add Healthcheck, once python server is ready
# Defining Healthcheck
#HEALTHCHECK --interval=15s --timeout=10s --start-period=30s --retries=3 \
#CMD ["/usr/bin/wget", "--no-verbose", "--tries=1", "--spider", "http://localhost:8080/api/health/liveness"]


# Redeclare Source Digest to be used in the build context
# https://docs.docker.com/engine/reference/builder/#understand-how-arg-and-from-interact
ARG COMMIT_HASH
ARG VERSION
LABEL org.opencontainers.image.title="core-lib" \
      org.opencontainers.image.revision=$COMMIT_HASH \
      org.opencontainers.image.version=$VERSION
###########################
# Image metadata - END
###########################

# Create user and group early
RUN groupadd -g $GROUPID appuser && \
    useradd -u $USERID -g $GROUPID -m appuser

WORKDIR /usr/src/app

# Install uv
RUN pip install --no-cache-dir uv

# Copy lock files
COPY --chown=$USERID:$GROUPID pyproject.toml uv.lock ./

# Install dependencies with BuildKit cache mount to avoid re-downloading packages
# Set UV_PYTHON_INSTALL_DIR to a location accessible by non-root user
#
# UV_COMPILE_BYTECODE=1: write .pyc at build time. uv does not by default,
# and the image root is read-only when it runs, so every interpreter start
# recompiled every torch/transformers module from source: measured on gpu-node-1,
# importing torch+transformers takes 17-19 s without bytecode and 5 s with.
ENV UV_COMPILE_BYTECODE=1
RUN --mount=type=cache,target=/root/.cache/uv,uid=$USERID,gid=$GROUPID \
    UV_PYTHON_INSTALL_DIR=/usr/local/share/uv/python \
    uv sync --frozen --no-dev

# Copy application code
COPY --chown=$USERID:$GROUPID src ./src
# The package's own modules too; uv only compiles what it installs.
RUN .venv/bin/python -m compileall -q src
COPY --chown=$USERID:$GROUPID java-module ./java-module

# Create cache directory for runtime
RUN mkdir -p /.cache/uv && chown $USERID:$GROUPID /.cache

# Run as User (not root)
USER $USERID:$GROUPID

CMD [".venv/bin/python", "-m", "src.example_package.main"]

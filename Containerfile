FROM ghcr.io/astral-sh/uv:0.13.12-python3.14-trixie-slim@sha256:43543ac0088cb17d2d690ee9a837bbabbdf4a7ca688789514390ef5839cb4401
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY . /src
# .git is not copied, so release builds pass the version in; others use the fallback.
ARG SETUPTOOLS_SCM_PRETEND_VERSION
RUN uv export --project /src --locked --no-hashes --no-emit-project --format requirements-txt > /tmp/requirements.txt \
    && uv pip install --system --no-cache -r /tmp/requirements.txt /src \
    && rm -rf /src /tmp/requirements.txt

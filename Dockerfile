# CleanInsider live trading daemon (v2).
#
# python:3.12-slim rather than 3.13: PyYAML 6.0.1 (pinned in
# requirements/live.txt) publishes no CPython 3.13 manylinux wheels, and the
# slim image has no compiler.
#
#   docker compose up -d --build        (see deploy/README_LIVE.md)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Match the host user that owns ./state and ./logs (bind mounts) so the
# non-root container user can write them. Override with --build-arg.
ARG APP_UID=1000
ARG APP_GID=1000

WORKDIR /app

COPY requirements/live.txt requirements/live.txt
RUN pip install --only-binary=:all: -r requirements/live.txt

RUN groupadd --gid "${APP_GID}" app \
    && useradd --uid "${APP_UID}" --gid "${APP_GID}" --no-create-home \
       --shell /usr/sbin/nologin app \
    && mkdir -p /app/state /app/logs/live \
    && chown -R app:app /app/state /app/logs

COPY --chown=app:app src/ ./src/
COPY --chown=app:app run_live.py ./
COPY --chown=app:app config/ ./config/
COPY --chown=app:app scripts/healthcheck.py ./scripts/healthcheck.py

USER app

VOLUME ["/app/state", "/app/logs"]

# Heartbeat is written every loop (~15 s active, <=60 s idle overnight).
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s --retries=3 \
    CMD ["python", "scripts/healthcheck.py", "--db", "/app/state/live.db", "--max-age-seconds", "180"]

ENTRYPOINT ["python", "run_live.py"]
CMD ["run", "--config", "config/live.yaml"]

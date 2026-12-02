# Backend-only image: Python 3.12 + the TinyTracks worker (no Electron UI).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TINYTRACKS_DATA_DIR=/data

WORKDIR /app

COPY python/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY python/scripts ./scripts

# Models and the database live here; mount a volume to keep them.
VOLUME ["/data"]

# The worker only binds loopback, so run with --network host and reach it at 127.0.0.1.
# TINYTRACKS_TOKEN must be passed at run time (-e TINYTRACKS_TOKEN=...); it is not baked in.
CMD ["python", "scripts/worker.py", "--host", "127.0.0.1", "--port", "8000"]

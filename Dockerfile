FROM python:3.15-slim-trixie
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 VECTOR_SCAN_DB=/data/index.sqlite3
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app && useradd --uid 10001 --gid app app \
    && install -d -o app -g app /data
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt
COPY vector_scan/ /app/vector_scan/
USER app
STOPSIGNAL SIGINT
ENTRYPOINT ["python", "-m", "vector_scan"]

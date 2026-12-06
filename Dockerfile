FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 VECTOR_SCAN_DB=/data/index.sqlite3
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app app \
    && install -d -o app -g app /data
COPY vector_scan/ /app/vector_scan/
USER app
ENTRYPOINT ["python", "-m", "vector_scan"]

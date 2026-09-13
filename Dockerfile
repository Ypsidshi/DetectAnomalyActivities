# Slim base keeps the image small; wheels for pandas/scikit-learn are prebuilt.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ADA_DB_PATH=/data/logs.db \
    ADA_REPORT_DIR=/data/reports

WORKDIR /app

# Dependencies first so the layer is cached across code changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

# Run as a non-root user; /data is the only writable path the app needs.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /data \
    && chown -R appuser:appuser /data
USER appuser
VOLUME ["/data"]

ENTRYPOINT ["python", "-m", "anomaly_detection"]
CMD ["run"]

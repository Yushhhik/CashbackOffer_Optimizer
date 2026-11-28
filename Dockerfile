FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY config.yaml pytest.ini ./

RUN useradd -m app \
    && mkdir -p data/raw data/processed output \
    && chown -R app:app /app

USER app

CMD ["python", "-m", "scripts.run_pipeline", "--mode", "full"]
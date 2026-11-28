
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY config.yaml pytest.ini ./
COPY artifacts ./artifacts

RUN useradd -m app \
    && mkdir -p data/processed output \
    && chown -R app:app /app

USER app

CMD ["sh", "-c", "python scripts/build_features.py && python scripts/generate_submission.py && python scripts/validate_submission.py"]

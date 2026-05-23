FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY football.db src/football.db

EXPOSE 8000

ENV PYTHONPATH=/app

CMD sh -c "uvicorn src.app.api:app --host 0.0.0.0 --port ${PORT:-8000}"

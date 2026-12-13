# Image for the notes API. Not built here (no Docker on the machine these files were written on).
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
# JWT_SECRET comes from the environment (a secrets manager in production), never from the image
# One worker: the demo keeps its database (SQLite), cache and rate-limit buckets in the process, and
# separate workers would each have their own copy. With Postgres and Redis, raise --workers or add replicas.
ENV DB_PATH=/tmp/notes.db
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# Runtime is pure standard library; the lock file pins the only (test-time) dependencies.
FROM python:3.12.7-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements-dev.lock .
RUN pip install --no-cache-dir -r requirements-dev.lock
COPY . .
CMD ["python", "-m", "yubi_mm", "run"]

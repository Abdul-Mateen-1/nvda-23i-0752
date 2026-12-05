FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 DVC_NO_ANALYTICS=true DVC_SITE_CACHE_DIR=/tmp/dvc-cache

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY .dvc/config .dvc/config
COPY data/*.dvc data/
COPY data-cache/ data-cache/
RUN python -m dvc pull \
    && mkdir /data \
    && ln -s /app/data/changed.csv /data/nvda.csv

COPY src/ src/
COPY tests/ tests/
COPY evidence/training/ evidence/training/

CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

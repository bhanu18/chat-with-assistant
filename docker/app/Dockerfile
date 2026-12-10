FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/data/huggingface

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 tzdata \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py instruction.md ./
COPY agents/ agents/
COPY configs/ configs/
COPY jobs/ jobs/
COPY logger/ logger/
COPY model/ model/
COPY skills/ skills/
COPY telegram_handlers/ telegram_handlers/
COPY telegram_helpers/ telegram_helpers/
COPY tools/ tools/
COPY workers/ workers/
CMD ["python", "main.py"]

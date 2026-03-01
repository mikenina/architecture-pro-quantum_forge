FROM python:3.11-slim

# для FAISS
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY ./dockerfiles/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ./config.py .
COPY ./main.py .
COPY ./app ./app

RUN mkdir -p /app/logs && chmod 777 /app/logs
RUN mkdir -p /app/data/raw /app/data/processed /app/vector_store


COPY .env .env
COPY .env.local .env.local

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
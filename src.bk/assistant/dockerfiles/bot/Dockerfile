FROM python:3.11-slim

WORKDIR /app

COPY ./dockerfiles/bot/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ./config.py .
COPY ./telegram_bot.py .

RUN mkdir -p /app/logs && chmod 777 /app/logs

COPY .env .env
COPY .env.local .env.local

CMD ["python", "telegram_bot.py"]

## Инструкция по развертыванию AI-ассистента

```bash
touch ./.env.local
```

### Разворачиваем LLM
```bash
docker-compose up -d ollama
sleep 10
docker exec ollama ollama pull llama3.1:8b
```

Проверяем модель
```bash
docker ps
docker logs ollama --tail 20

curl http://localhost:11434/api/tags

# Интерактивный тест модели
docker exec -it ollama ollama run llama3.1:8b
```

### Разворачиваем API
```bash
docker-compose build assistant-app
docker-compose up -d assistant-app
```

Проверяем работу API
```bash
docker ps
docker logs assistant-app --tail 20
```

Доступные эндпоинты

```bash
curl http://localhost:8000/health; echo
```
```bash
curl http://localhost:8000/model-info; echo
```
```bash
curl -X POST http://localhost:8000/ask   -H "Content-Type: application/json"   -d '{"question": "кто такой А.С. Пушкин?"}'; echo
```

### Разворачиваем Telegram-бота
Переопределите значение ```TELEGRAM_TOKEN=``` в ```.env.local```

```bash
docker-compose build telegram-bot
docker-compose up -d telegram-bot
```

Проверяем контейнер
```bash
docker ps
docker logs telegram-bot --tail 20
```

Протестировать бота

https://t.me/EduStarscienceAssistantBot
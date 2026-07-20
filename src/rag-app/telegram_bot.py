import logging
import asyncio
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
import httpx
import os
import sys
import datetime

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
API_URL = os.getenv("API_URL", "http://api-server:8000")
API_TIMEOUT = int(os.getenv("API_TIMEOUT", "300"))

API_ASK_URL = f"{API_URL}/ask"
API_HEALTH_URL = f"{API_URL}/health"
MAX_MESSAGE_LENGTH = 4096  # Лимит Telegram

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

def format_timestamp(timestamp):
    """Преобразует timestamp в читаемую дату"""
    if timestamp and timestamp != 'Неизвестно':
        try:
            dt = datetime.datetime.fromtimestamp(float(timestamp))
            return dt.strftime("%Y-%m-%d %H:%M")
        except:
            return str(timestamp)
    return "неизвестно"

async def check_api_health() -> bool:
    """Проверяет доступность API"""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(API_HEALTH_URL)
            return resp.status_code == 200
    except Exception:
        return False

async def get_assistant_response(question: str) -> dict:
    """Получает ответ и источники от ассистента"""
    try:
        async with httpx.AsyncClient(timeout=API_TIMEOUT) as client:
            payload = {"question": question, "stream": False}
            resp = await client.post(API_ASK_URL, json=payload)
            resp.raise_for_status()
            return resp.json()

    except httpx.TimeoutException:
        return {"response": "⏳ Таймаут. Попробуйте позже.", "sources": []}
    except Exception as e:
        logger.error(f"API ошибка: {e}")
        return {"response": "🔌 Ошибка соединения с ассистентом.", "sources": []}

def split_long_message(text: str) -> list:
    """Разбивает длинное сообщение на части"""
    if len(text) <= MAX_MESSAGE_LENGTH:
        return [text]

    parts = []
    while text:
        if len(text) <= MAX_MESSAGE_LENGTH:
            parts.append(text)
            break

        # Ищем место для разрыва
        split_point = text.rfind('\n', 0, MAX_MESSAGE_LENGTH)
        if split_point == -1:
            split_point = text.rfind('. ', 0, MAX_MESSAGE_LENGTH)
        if split_point == -1:
            split_point = text.rfind(' ', 0, MAX_MESSAGE_LENGTH)
        if split_point == -1:
            split_point = MAX_MESSAGE_LENGTH

        parts.append(text[:split_point].strip())
        text = text[split_point:].strip()

    return parts

def format_sources(sources: list) -> str:
    """Форматирует источники с датами"""
    if not sources:
        return ""

    source_text = "\n\n📚 *Источники:*\n"
    for src in sources:
        file_name = src.get('file', 'Неизвестно')
        modified = format_timestamp(src.get('modified_at'))
        indexed = format_timestamp(src.get('indexed_at'))

        source_text += f"• `{file_name}`\n"
        if modified != "неизвестно":
            source_text += f"  📅 Файл изменён: {modified}\n"
        if indexed != "неизвестно":
            source_text += f"  📅 Индексирован: {indexed}\n"

    return source_text

def get_menu() -> str:
    """Возвращает меню команд"""
    return (
        "\n\n---\n"
        "📌 *Меню*\n"
        "/start - Начать\n"
        "/help - Помощь\n"
        "/status - Статус\n"
        "/model - Информация о модели\n"
        "Просто напишите вопрос, чтобы продолжить"
    )

# === ОБРАБОТЧИКИ TELEGRAM ===
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /start"""
    welcome = (
        "🤖 *Ассистент по звёздословию*\n\n"
        "Задавайте вопросы о:\n"
        "• Сплавнях и сложнях\n"
        "• Звёздоорах\n"
        "• Точке Ноль\n"
        "• Первосиянии\n\n"
        "Команды:\n"
        "/help — справка\n"
        "/status — статус\n"
        "/model — о модели"
    )
    await update.message.reply_text(welcome, parse_mode='Markdown')

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /help"""
    help_text = (
        "📖 *Помощь*\n\n"
        "Просто напишите вопрос.\n\n"
        "Примеры:\n"
        "• Что такое мерцач?\n"
        "• Объясни Точку Ноль\n"
        "• Перечисли все беззиждные крупицы\n"
        "• Из чего состоят зримые тела?\n"
        "• Какой размер имеют зопсы?\n\n"
        "Команды:\n"
        "/start — начать\n"
        "/status — статус\n"
        "/model — о модели"
    )
    await update.message.reply_text(help_text, parse_mode='Markdown')

async def status_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /status"""
    is_healthy = await check_api_health()
    status = "🟢 Работает" if is_healthy else "🔴 Недоступен"

    status_text = f"*Статус:* {status}\n"
    status_text += f"*API:* {API_URL}\n\n"

    if is_healthy:
        status_text += "✅ Ассистент готов к вопросам"
    else:
        status_text += "❌ Есть проблемы!"

    await update.message.reply_text(status_text, parse_mode='Markdown')

async def model_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /model"""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{API_URL}/model-info")
            if resp.status_code == 200:
                data = resp.json()
                status = data.get('status', '?')
                llm_model = data.get('llm_model', '?')
                temperature = data.get('temperature', '?')
                top_k = data.get('top_k', '?')
                top_p = data.get('top_p', '?')
                rag_embedding = data.get('rag_embedding_model', '?')
                retrieval_k = data.get('retrieval_top_k', '?')
                chunk_size = data.get('chunk_size', '?')
                chunk_overlap = data.get('chunk_overlap', '?')
                total_chunks = data.get('total_chunks', '?')

                model_text = (
                    f"📊 Статус: {status}\n\n"
                    f"🤖 Модель LLM\n"
                    f"• Модель: {llm_model}\n"
                    f"• Температура: {temperature}\n"
                    f"• top_k: {top_k}\n"
                    f"• top_p: {top_p}\n\n"
                    f"🎯 Embedding model\n"
                    f"• Модель: {rag_embedding}\n"
                    f"• RETRIEVAL_TOP_K: {retrieval_k}\n\n"
                    f"• Размер чанка: {chunk_size}\n"
                    f"• Перекрытие: {chunk_overlap}\n"
                    f"• Всего чанков: {total_chunks}"
                )
                await update.message.reply_text(model_text, parse_mode='Markdown')
            else:
                await update.message.reply_text("⚠️ Не удалось получить информацию")
    except Exception as e:
        logger.error(f"Ошибка в /model: {e}")
        await update.message.reply_text("❌ Ошибка подключения")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработчик сообщений"""
    user_msg = update.message.text

    # Пропускаем команды
    if user_msg.startswith('/'):
        return

    user = update.effective_user
    logger.info(f"Вопрос от @{user.username or user.first_name}: {user_msg[:50]}...")

    # Показываем "печатает"
    await update.message.chat.send_action(action="typing")

    # Получаем ответ с источниками
    response_data = await get_assistant_response(user_msg)

    # Формируем полный ответ
    full_response = response_data.get("response", "❌ Нет ответа")

    # Добавляем источники, если есть
    sources = response_data.get("sources", [])
    if sources:
        full_response += format_sources(sources)

    # Добавляем меню
    full_response += get_menu()

    # Отправляем ответ частями если нужно
    parts = split_long_message(full_response)
    for i, part in enumerate(parts):
        if i == 0:
            await update.message.reply_text(part, parse_mode='Markdown')
        else:
            await update.message.reply_text(f"*(продолжение)*\n\n{part}", parse_mode='Markdown')

        if i < len(parts) - 1:
            await asyncio.sleep(0.3)

    logger.info(f"Ответ отправлен (источников: {len(sources)})")

async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработчик ошибок"""
    logger.error(f"Ошибка: {context.error}")
    if update and update.effective_message:
        await update.effective_message.reply_text("⚠️ Произошла ошибка")

# === ЗАПУСК ===
def main():
    """Основная функция"""
    if not TELEGRAM_TOKEN:
        logger.critical("❌ TELEGRAM_TOKEN не задан!")
        sys.exit(1)

    logger.info(f"🚀 Бот запускается...")
    logger.info(f"📡 API: {API_URL}")

    # Создаём приложение
    app = Application.builder().token(TELEGRAM_TOKEN).build()

    # Регистрируем обработчики
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("status", status_cmd))
    app.add_handler(CommandHandler("model", model_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_error_handler(error_handler)

    # Запускаем
    logger.info("✅ Бот запущен")
    app.run_polling(drop_pending_updates=True)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        logger.info("⏹️ Остановлен")
    except Exception as e:
        logger.critical(f"❌ Критическая ошибка: {e}")
        sys.exit(1)
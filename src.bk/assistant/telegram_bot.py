import logging
import asyncio
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
import httpx
import os
import sys
from config import settings

TELEGRAM_TOKEN = settings.telegram_token
API_URL = settings.api_url
API_TIMEOUT = settings.api_timeout

API_ASK_URL = f"{API_URL}/ask"
API_HEALTH_URL = f"{API_URL}/health"
MAX_MESSAGE_LENGTH = 4096  # Лимит Telegram

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

async def check_api_health() -> bool:
    """Проверяет доступность API"""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(API_HEALTH_URL)
            return resp.status_code == 200
    except Exception:
        return False

async def get_assistant_response(question: str) -> str:
    """Получает ответ от ассистента"""
    try:
        async with httpx.AsyncClient(timeout=API_TIMEOUT) as client:
            payload = {"question": question, "stream": False}
            resp = await client.post(API_ASK_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "❌ Ответ не получен")

    except httpx.TimeoutException:
        return "⏳ Таймаут. Попробуйте позже."
    except Exception as e:
        logger.error(f"API ошибка: {e}")
        return "🔌 Ошибка соединения с ассистентом."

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
        "• Что такое искрица?\n"
        "• Объясни Точку Ноль\n"
        "• Что такое сплавень?\n\n"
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
        status_text += "❌ Проверьте:\n"
        status_text += "1. Запущен ли assistant-app\n"
        status_text += "2. Работает ли Ollama"

    await update.message.reply_text(status_text, parse_mode='Markdown')

async def model_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /model"""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{API_URL}/model-info")
            if resp.status_code == 200:
                data = resp.json()
                model_text = (
                    "🤖 *Модель*\n\n"
                    f"• Модель: `{data.get('model', '?')}`\n"
                    f"• Контекст: `{data.get('parameters', {}).get('num_ctx', '?')}`\n"
                    f"• Температура: `{data.get('temperature', '?')}`\n"
                )
            else:
                model_text = "⚠️ Не удалось получить информацию"
    except Exception:
        model_text = "❌ Ошибка подключения"

    await update.message.reply_text(model_text, parse_mode='Markdown')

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

    # Получаем ответ
    response = await get_assistant_response(user_msg)

    # Отправляем ответ частями если нужно
    parts = split_long_message(response)
    for i, part in enumerate(parts):
        if i == 0:
            await update.message.reply_text(part)
        else:
            await update.message.reply_text(f"*(продолжение)*\n\n{part}", parse_mode='Markdown')

        if i < len(parts) - 1:
            await asyncio.sleep(0.3)

    logger.info(f"Ответ отправлен")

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
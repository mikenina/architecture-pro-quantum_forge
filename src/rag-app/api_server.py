import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import logging
import traceback
import os
import warnings
import subprocess
import datetime
from typing import Optional, Dict, Any, List

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent))

# Импортируем только нужные функции
from rag_chat import init_components, create_qa_chain
import config

# Настройка логирования
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # ✅ asctime
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Отключаем предупреждения
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*on_event is deprecated.*")

# Создаём FastAPI приложение
app = FastAPI(title="RAG Assistant API")

# Глобальные переменные
rag_components = None
qa_chain = None
llm = None
vectorstore = None

# Pydantic модели
class QuestionRequest(BaseModel):
    question: str
    stream: bool = False

class AnswerResponse(BaseModel):
    response: str
    sources: Optional[List[Dict[str, str]]] = None
    error: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    rag: str
    message: Optional[str] = None

# Функция инициализации (без декоратора on_event)
def init_rag_system():
    """Инициализация RAG-системы"""
    global rag_components, qa_chain, llm, vectorstore

    logger.info("="*60)
    logger.info("🚀 ЗАПУСК RAG API СЕРВЕРА")
    logger.info("="*60)

    try:
        logger.info("🔄 Инициализация RAG компонентов...")

        # Загружаем компоненты
        vectorstore, llm, embeddings = init_components()
        qa_chain = create_qa_chain(vectorstore, llm)
        rag_components = (vectorstore, llm, embeddings)

        logger.info("✅ RAG система успешно загружена")
        logger.info(f"📊 Модель: {config.LLM_MODEL_PATH}")
        logger.info(f"📊 Эмбеддинги: {config.EMBEDDING_MODEL_NAME}")
        logger.info("="*60)
        return True

    except Exception as e:
        logger.error(f"❌ Ошибка инициализации: {e}")
        logger.error(traceback.format_exc())
        logger.error("⚠️ API продолжает работу, но RAG недоступен")
        return False

def format_timestamp(timestamp):
    """Преобразует timestamp в читаемую дату"""
    if timestamp:
        dt = datetime.datetime.fromtimestamp(timestamp)
        return dt.strftime("%Y-%m-%d %H:%M")
    return "неизвестно"

# Инициализируем при старте
import threading
init_thread = threading.Thread(target=init_rag_system, daemon=True)
init_thread.start()

# Эндпоинты
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Проверка здоровья API"""
    if qa_chain is None:
        return HealthResponse(
            status="degraded",
            rag="not_loaded",
            message="RAG system initializing (загрузка может занять 1-2 минуты)"
        )
    return HealthResponse(status="ok", rag="loaded")

@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """Получение ответа от RAG-системы"""
    if qa_chain is None:
        return AnswerResponse(
            response="⏳ RAG система загружается. Подождите 1-2 минуты и попробуйте снова.",
            error="initializing"
        )

    try:
        logger.info(f"📝 Вопрос: {request.question[:100]}...")

        # Получаем ответ
        result = qa_chain.invoke({"query": request.question})

        # Собираем источники
        sources = []
        if result.get('source_documents'):
            seen = set()
            for doc in result['source_documents']:
                source = doc.metadata.get('source', 'Неизвестно')
                if source not in seen:
                    modified_at = doc.metadata.get('last_modified', 'Неизвестно')
                    indexed_at = doc.metadata.get('indexed_at', 'Неизвестно')
                    modified_at_str = format_timestamp(modified_at)
                    indexed_at_str = format_timestamp(indexed_at)
                    sources.append({
                        "file": source,
                        "modified_at": modified_at_str,
                        "indexed_at": indexed_at_str,
                        "preview": doc.page_content[:200] + "..."
                    })
                    seen.add(source)

        logger.info(f"✅ Ответ сгенерирован")

        return AnswerResponse(
            response=result['result'],
            sources=sources if sources else None
        )

    except Exception as e:
        logger.error(f"❌ Ошибка: {e}")
        logger.error(traceback.format_exc())
        return AnswerResponse(
            response="❌ Произошла внутренняя ошибка",
            error=str(e)
        )

@app.get("/info")
async def get_info():
    """
    Возвращает информацию о текущем индексе,
    вызывая ingest.py --info внутри контейнера
    """
    try:
        # Запускаем ingest.py --info и захватываем вывод
        result = subprocess.run(
            ["python", "ingest.py", "--info"],
            capture_output=True,
            text=True,
            timeout=30
        )

        if result.returncode == 0:
            # Возвращаем структурированный ответ
            return {
                "status": "success",
                "output": result.stdout,
                "info": parse_info_output(result.stdout)  # опционально
            }
        else:
            return {
                "status": "error",
                "output": result.stderr
            }
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "message": "Timeout while getting info"
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

@app.get("/status")
async def get_status():
    """Статус загрузки RAG системы"""
    if qa_chain is None:
        return {"status": "loading", "message": "RAG system is being initialized"}
    else:
        return {"status": "ready", "message": "RAG system is ready"}

def parse_info_output(output: str) -> dict:
    """
    Парсит вывод ingest.py --info в структурированный формат
    """
    result = {}
    lines = output.split('\n')
    for line in lines:
        if 'Всего чанков:' in line:
            result['total_chunks'] = line.split(':')[1].strip()
        elif 'Уникальных файлов:' in line:
            result['unique_files'] = line.split(':')[1].strip()
        elif 'Модель эмбеддингов:' in line:
            result['embedding_model'] = line.split(':')[1].strip()
        elif 'Размер чанка:' in line:
            result['chunk_size'] = line.split(':')[1].strip()
    return result

@app.get("/model-info")
async def model_info():
    """
    Возвращает базовую информацию о моделях и параметрах
    """
    if qa_chain is None:
        return {
            "status": "initializing",
            "rag_embedding_model": config.EMBEDDING_MODEL_NAME,
            "llm_model": Path(config.LLM_MODEL_PATH).name,
            "temperature": 0,
            "top_k": 0,
            "top_p": 0,
            "retrieval_top_k": config.RETRIEVAL_TOP_K
        }

    try:
        return {
            "status": "ready",
            "rag_embedding_model": config.EMBEDDING_MODEL_NAME,
            "llm_model": Path(config.LLM_MODEL_PATH).name,
            "temperature": getattr(llm, 'temperature', 0),
            "top_k": getattr(llm, 'top_k', 0),
            "top_p": getattr(llm, 'top_p', 0),
            "retrieval_top_k": config.RETRIEVAL_TOP_K,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "total_chunks": len(vectorstore.get()['ids']) if vectorstore else 0
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

if __name__ == "__main__":
    logger.info(f"🚀 Запуск API сервера на {config.API_HOST}:{config.API_PORT}")
    uvicorn.run(
        "api_server:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=False,
        log_level="info"
    )
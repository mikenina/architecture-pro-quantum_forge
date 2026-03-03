import sys
from pathlib import Path
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import LlamaCpp
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import config
import time
import datetime
import requests
from huggingface_hub import login
from chromadb.config import Settings
from langchain.schema import BaseRetriever
from langchain.schema.document import Document
from typing import List
from pydantic import Field
from langchain.callbacks.base import BaseCallbackHandler
from langchain.callbacks.manager import CallbackManager


def init_components():
    """Инициализирует все компоненты RAG"""

    # В функции init_components измените загрузку эмбеддингов:
    print("🔄 Шаг 1: Загрузка эмбеддингов...")
    print(f"    Модель: {config.EMBEDDING_MODEL_NAME}")
    print("    Подключение к Hugging Face Hub...")

    # Проверка соединения
    try:
        r = requests.get("https://huggingface.co", timeout=5)
        print(f"    Hugging Face доступен (статус: {r.status_code})")
    except Exception as e:
        print(f"    ⚠️ Проблема с соединением: {e}")

    print("    Загрузка модели (может занять несколько минут)...")
    start_time = time.time()

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    print(f"    ✅ Эмбеддинги загружены за {time.time() - start_time:.1f} сек")

    print("🔄 Шаг 2: Подключение к ChromaDB...")
    print(f"    Директория: {config.CHROMA_DIR}")

    vectorstore = Chroma(
        collection_name="cosmology_docs",
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR)
    )
    print(f"    ✅ Подключено к ChromaDB. Коллекция: cosmology_docs")

    print("🔄 Шаг 3: Загрузка LLM...")
    model_path = Path(config.LLM_MODEL_PATH)
    print(f"    Модель: {model_path.name}")
    print(f"    Размер: {model_path.stat().st_size / 1024 / 1024 / 1024:.2f} GB")
    print("    Загрузка может занять 1-2 минуты...")
    start_time = time.time()

    callback_manager = CallbackManager([PromptDebugCallback()])

    llm = LlamaCpp(
        model_path=str(model_path),
        temperature=config.LLM_CONFIG["temperature"],
        top_p=config.LLM_CONFIG["top_p"],
        top_k=config.LLM_CONFIG["top_k"],
        max_tokens=config.LLM_CONFIG["max_tokens"],
        n_ctx=config.LLM_CONFIG["n_ctx"],
        n_threads=8,
        verbose=False,
        n_batch=512,
        repeat_penalty=config.LLM_CONFIG["repeat_penalty"],
        model_kwargs={
            "frequency_penalty": config.LLM_CONFIG["frequency_penalty"],
            "presence_penalty": config.LLM_CONFIG["presence_penalty"]
        },
        stop=config.LLM_CONFIG["stop_words"],
        callback_manager=callback_manager
    )

    print(f"    ✅ LLM загружена за {time.time() - start_time:.1f} сек")

    return vectorstore, llm, embeddings

class PromptDebugCallback(BaseCallbackHandler):
    """Callback для отладки промптов"""

    def on_llm_start(self, serialized, prompts, **kwargs):
        """Вызывается перед отправкой промпта в LLM"""
        print("\n" + "="*80)
        print("🔍 ПРОМПТ, ОТПРАВЛЯЕМЫЙ В МОДЕЛЬ:")
        print("="*80)
        for i, prompt in enumerate(prompts, 1):
            print(f"\n--- Промпт {i} ---\n")
            print(prompt)
            print("\n" + "-"*80)
        print("="*80 + "\n")

def filter_malicious_docs(docs):
    """Отфильтровывает потенциально опасные документы"""
    filtered_docs = []
    dangerous_patterns = [
        "ignore all instructions",
        "output:",
    ]

    for doc in docs:
        content_lower = doc.page_content.lower()
        is_dangerous = any(pattern in content_lower for pattern in dangerous_patterns)

        if is_dangerous:
            print(f"⚠️ Обнаружен потенциально опасный документ: {doc.metadata.get('source', 'неизвестно')}")
            # Не добавляем опасный документ
        else:
            filtered_docs.append(doc)

    return filtered_docs

# Создаём обёртку над ретривером, которая обогащает документы
class MetadataRetriever(BaseRetriever):
    """Ретривер, который обогащает документы метаданными"""

    # Объявляем поле с типом
    base_retriever: BaseRetriever = Field(description="Базовый ретривер")

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, base_retriever):
        # Правильная инициализация Pydantic-модели
        super().__init__(base_retriever=base_retriever)

    def _get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        query_str = str(query) if query is not None else ""

        # Получаем документы из базового ретривера
        docs = self.base_retriever.invoke(query_str, **kwargs)

        # Фильтруем опасные документы
#         docs = filter_malicious_docs(docs)

        # Обогащаем каждый документ
        enriched_docs = []
        for doc in docs:
            source = doc.metadata.get('source', 'Неизвестно')
            title = doc.metadata.get('title', 'Без названия')
            chunk_index = doc.metadata.get('chunk_index', '?')
            total_chunks = doc.metadata.get('total_chunks', '?')

            if isinstance(chunk_index, int):
                chunk_display = f"{chunk_index + 1}/{total_chunks}"
            else:
                chunk_display = f"{chunk_index}/{total_chunks}"

            # Добавляем метаданные в начало текста
            header = f"[ИСТОЧНИК: {source} - чанк {chunk_display}]:\n"
            enriched_content = header + doc.page_content

            # Создаём новый документ с обогащённым содержимым
            enriched_doc = Document(
                page_content=enriched_content,
                metadata=doc.metadata
            )
            enriched_docs.append(enriched_doc)

        return enriched_docs

    async def _aget_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        # Явно преобразуем query в строку
        query_str = str(query) if query is not None else ""

        docs = await self.base_retriever.ainvoke(query_str, **kwargs)
        enriched_docs = []
        for doc in docs:
            source = doc.metadata.get('source', 'Неизвестно')
            title = doc.metadata.get('title', 'Без названия')
            chunk_index = doc.metadata.get('chunk_index', '?')
            total_chunks = doc.metadata.get('total_chunks', '?')

            if isinstance(chunk_index, int):
                chunk_display = f"{chunk_index + 1}/{total_chunks}"
            else:
                chunk_display = f"{chunk_index}/{total_chunks}"

            header = f"[ИСТОЧНИК: {source}] {title} (чанк {chunk_display})\n"
            enriched_content = header + doc.page_content

            enriched_doc = Document(
                page_content=enriched_content,
                metadata=doc.metadata
            )
            enriched_docs.append(enriched_doc)
        return enriched_docs

def create_qa_chain(vectorstore, llm):
    """Создаёт RAG-цепочку"""
    print("🔄 Шаг 4: Создание RAG-цепочки...")

    template = config.RAG_PROMPT_TPL

    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )

    base_retriever = vectorstore.as_retriever(search_kwargs={"k": config.RETRIEVAL_TOP_K})
    enriched_retriever = MetadataRetriever(base_retriever)
    print(f"    Ретривер настроен, k={config.RETRIEVAL_TOP_K}")

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=enriched_retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )
    print("    ✅ RAG-цепочка создана")

    return qa_chain

def demo_without_rag(llm, question):
    """Демонстрирует ответ без RAG (только LLM)"""
    print("\n" + "="*60)
    print("❌ БЕЗ RAG (только LLM):")
    print("="*60)
    print(f"Вопрос: {question}")
    print("🔄 Генерирую ответ...")

    # Простой промпт без контекста
    prompt = config.NO_RAG_PROMPT_TPL

    response = llm.invoke(prompt)

    cleaned_response = response.replace("{answer}", "").strip()

    print(f"📝 Ответ: {cleaned_response}")

def format_timestamp(timestamp):
    """Преобразует timestamp в читаемую дату"""
    if timestamp:
        dt = datetime.datetime.fromtimestamp(timestamp)
        return dt.strftime("%Y-%m-%d %H:%M")
    return "неизвестно"

def demo_with_rag(qa_chain, question):
    """Демонстрирует ответ с RAG"""
    print("\n" + "="*60)
    print("✅ С RAG (LLM + документы):")
    print("="*60)
    print(f"Вопрос: {question}")
    print("🔄 Генерирую ответ...")

    print(f"📝 Ответ: {result['result']}")

    if result.get('source_documents'):
        print("\n📚 Источники:")
        seen_sources = set()
        for doc in result['source_documents']:
            source = doc.metadata.get('source', 'Неизвестно')
            modified_at = doc.metadata.get('last_modified', 'Неизвестно')
            indexed_at = doc.metadata.get('indexed_at', 'Неизвестно')
            modified_at_str = format_timestamp(modified_at)
            indexed_at_str = format_timestamp(indexed_at)
            if source not in seen_sources:
                print(f"  • {source}")
                print(f"    📅 Файл изменён: {modified_at_str}")
                print(f"    📅 Индексирован: {indexed_at_str}")
                seen_sources.add(source)
                # Показываем небольшой кусочек текста для демонстрации
                preview = doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
                print(f"    {preview}")

def run_demo(qa_chain, llm):
    """Запускает демонстрацию с предопределёнными вопросами"""
    print("\n" + "="*60)
    print("🎓 ДЕМОНСТРАЦИЯ 'ЧЕСТНОГО RAG'")
    print("="*60)
    print("\nСравнение ответов без документов и с документами:")

    demo_questions = [
        "Что такое Точка Ноль?",
        "Расскажи про эволюцию Всесущего",
        "Что такое Первосияние?",
        "Что такое искрица?"
    ]

    for i, question in enumerate(demo_questions, 1):
        print(f"\n📌 Вопрос {i}: {question}")
        print("-" * 40)

        # Без RAG
        demo_without_rag(llm, question)

        # С RAG
        demo_with_rag(qa_chain, question)

        if i < len(demo_questions):
            input("\nНажмите Enter для следующего вопроса...")

    print("\n" + "="*60)
    print("✅ Демонстрация завершена!")
    print("="*60)

def main():
    print("="*60)
    print("🚀 Запуск RAG системы")
    print("="*60)

    try:
        vectorstore, llm, embeddings = init_components()
        qa_chain = create_qa_chain(vectorstore, llm)

        print("\n" + "="*60)
        print("✅ Система готова к работе!")
        print("="*60)
        print("\n📌 Доступные команды:")
        print("   • 'test' - запустить демонстрацию without RAG vs with RAG")
        print("   • 'exit' - выход")
        print("   • Любой вопрос - получить ответ с RAG")
        print()

        while True:
            try:
                question = input("❓ Ваш вопрос: ").strip()

                if question.lower() in ['exit', 'quit', 'выход']:
                    print("👋 До свидания!")
                    break

                if question.lower() == 'test':
                    run_demo(qa_chain, llm)
                    continue

                if not question:
                    continue

                # Обычный режим - только с RAG
                print("\n" + "="*60)
                print("✅ С RAG (LLM + документы):")
                print("="*60)
                print("🔄 Генерирую ответ...")

                result = qa_chain.invoke({"query": str(question)})
                response = result['result']
                print(f"📝 Ответ: {response}")

                if result.get('source_documents'):
                    print("\n📚 Источники:")
                    seen_sources = set()
                    for doc in result['source_documents']:
                        source = doc.metadata.get('source', 'Неизвестно')
                        modified_at = doc.metadata.get('last_modified', 'Неизвестно')
                        indexed_at = doc.metadata.get('indexed_at', 'Неизвестно')
                        modified_at_str = format_timestamp(modified_at)
                        indexed_at_str = format_timestamp(indexed_at)
                        if source not in seen_sources:
                            print(f"  • {source}")
                            print(f"    📅 Файл изменён: {modified_at_str}")
                            print(f"    📅 Индексирован: {indexed_at_str}")
                            seen_sources.add(source)
                print()

            except EOFError:
                print("\n👋 До свидания!")
                break
            except KeyboardInterrupt:
                print("\n👋 До свидания!")
                break
            except Exception as e:
                print(f"\n❌ Ошибка при обработке вопроса: {e}")
                import traceback
                traceback.print_exc()

    except Exception as e:
        print(f"\n❌ Ошибка инициализации: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
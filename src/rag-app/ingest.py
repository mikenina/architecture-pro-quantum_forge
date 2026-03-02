import time
import sys
import os
import glob
import shutil
import argparse
import hashlib
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import config

def extract_title_from_content(content, file_path):
    """Извлекает заголовок из содержимого файла"""
    lines = content.split('\n')
    for line in lines:
        line = line.strip()
        # Ищем заголовок Markdown (# Заголовок)
        if line.startswith('# '):
            return line[2:].strip()
        # Ищем любой непустой первый заголовок
        if line and not line.startswith('```'):
            # Если нет Markdown заголовка, используем первые 50 символов
            return line[:50] + "..." if len(line) > 50 else line
    return Path(file_path).stem.replace('_', ' ').replace('-', ' ')

def generate_chunk_id(doc_source, chunk_index, content):
    """Генерирует уникальный ID для чанка"""
    content_hash = hashlib.md5(content.encode('utf-8')).hexdigest()[:8]
    return f"{Path(doc_source).stem}_chunk_{chunk_index}_{content_hash}"

def load_documents(data_dir):
    """Загружает все .md файлы из указанной директории с метаданными"""
    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"❌ Директория {data_dir} не существует")
        return []

    documents = []
    md_files = glob.glob(os.path.join(data_dir, "**/*.md"), recursive=True)

    print(f"📄 Найдено {len(md_files)} .md файлов в {data_dir}")

    for file_path in md_files:
        try:
            loader = TextLoader(file_path, encoding="utf-8")
            docs = loader.load()

            # Извлекаем заголовок из содержимого
            title = extract_title_from_content(docs[0].page_content, file_path)

            for i, doc in enumerate(docs):
                # Базовые метаданные
                doc.metadata["source"] = os.path.basename(file_path)
                doc.metadata["path"] = file_path
                doc.metadata["title"] = title
                doc.metadata["directory"] = str(Path(file_path).parent)
                doc.metadata["file_size"] = os.path.getsize(file_path)
                doc.metadata["last_modified"] = os.path.getmtime(file_path)
                doc.metadata["indexed_at"] = time.time()

                # Добавляем информацию о документе в целом (для первого чанка)
                if i == 0:
                    doc.metadata["is_first_chunk"] = True
                    doc.metadata["total_chunks_in_file"] = 1  # будет обновлено после сплиттинга

            documents.extend(docs)
            print(f"  ✓ Загружен: {os.path.basename(file_path)} (заголовок: {title})")
        except Exception as e:
            print(f"  ✗ Ошибка загрузки {os.path.basename(file_path)}: {e}")

    print(f"✅ Загружено {len(documents)} документов")
    return documents

def split_documents(documents):
    """Разбивает документы на чанки с метаданными"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        keep_separator=True
    )

    chunks = text_splitter.split_documents(documents)

    # Группируем чанки по исходному файлу для подсчёта
    file_to_chunks = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        if source not in file_to_chunks:
            file_to_chunks[source] = []
        file_to_chunks[source].append(chunk)

    # Обогащаем метаданные для каждого чанка
    enriched_chunks = []
    for source, file_chunks in file_to_chunks.items():
        total_chunks = len(file_chunks)
        for idx, chunk in enumerate(file_chunks):
            # Добавляем информацию о чанке
            chunk.metadata["chunk_id"] = generate_chunk_id(source, idx, chunk.page_content)
            chunk.metadata["chunk_index"] = idx
            chunk.metadata["total_chunks"] = total_chunks
            chunk.metadata["chunk_size"] = len(chunk.page_content)
            chunk.metadata["chunk_start"] = idx * (config.CHUNK_SIZE - config.CHUNK_OVERLAP)

            # Добавляем превью для быстрого просмотра
            chunk.metadata["preview"] = chunk.page_content[:100] + "..." if len(chunk.page_content) > 100 else chunk.page_content

            # Добавляем информацию о соседних чанках
            if idx > 0:
                chunk.metadata["previous_chunk_id"] = generate_chunk_id(source, idx-1, file_chunks[idx-1].page_content)
            if idx < total_chunks - 1:
                chunk.metadata["next_chunk_id"] = generate_chunk_id(source, idx+1, file_chunks[idx+1].page_content)

            enriched_chunks.append(chunk)

    print(f"🔪 Получено {len(enriched_chunks)} чанков (размер чанка: {config.CHUNK_SIZE}, overlap: {config.CHUNK_OVERLAP})")

    # Статистика по файлам
    print("\n📊 Статистика по файлам:")
    for source, file_chunks in file_to_chunks.items():
        print(f"   • {source}: {len(file_chunks)} чанков")

    return enriched_chunks

def create_embeddings():
    """Создаёт модель эмбеддингов"""
    print(f"🔄 Загрузка модели эмбеддингов: {config.EMBEDDING_MODEL_NAME}")
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {'normalize_embeddings': True}

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    print("✅ Модель эмбеддингов загружена")
    return embeddings

def clear_chroma_db(target_dir=None):
    """
    Очищает индекс ChromaDB.
    Если target_dir указан - очищает только файлы из этой директории.
    Если target_dir не указан - очищает всю базу.
    """
    chroma_path = Path(config.CHROMA_DIR)
    if not chroma_path.exists():
        print("📂 Директория ChromaDB не найдена")
        return

    if target_dir is None:
        # Полная очистка
        print(f"🧹 Очистка ВСЕЙ ChromaDB в {chroma_path}...")
        confirm = input("⚠️ ВНИМАНИЕ: Это удалит ВСЕ индексированные документы! Продолжить? (y/N): ")
        if confirm.lower() == 'y':
            shutil.rmtree(chroma_path)
            print("✅ ChromaDB полностью очищена")
        else:
            print("⏭️ Операция отменена")
        return

    # Очистка только указанной директории
    target_full_path = Path(config.DATA_DIR) / target_dir
    if not target_full_path.exists():
        print(f"❌ Директория {target_full_path} не существует")
        return

    print("="*60)
    print(f"🧹 ОЧИСТКА ИНДЕКСА ДЛЯ ДИРЕКТОРИИ: {target_dir}")
    print("="*60)

    # Загружаем эмбеддинги
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    # Подключаемся к ChromaDB
    vectorstore = Chroma(
        collection_name="cosmology_docs",
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR)
    )

    # Получаем все данные из коллекции
    collection_data = vectorstore.get()

    if not collection_data or not collection_data['ids']:
        print("📊 Индекс пуст")
        return

    # Собираем ID чанков из целевой директории
    ids_to_delete = []
    files_found = set()

    for i, metadata in enumerate(collection_data['metadatas']):
        if metadata:
            file_path = metadata.get('path', '')
            # Проверяем, находится ли файл в целевой директории
            if str(target_full_path) in file_path:
                ids_to_delete.append(collection_data['ids'][i])
                files_found.add(metadata.get('source', 'неизвестно'))

    if not ids_to_delete:
        print(f"📂 В директории '{target_dir}' не найдено проиндексированных файлов")
        return

    print(f"📊 Найдено файлов в директории: {len(files_found)}")
    print(f"📄 Найдено чанков для удаления: {len(ids_to_delete)}")
    print("\n📁 Файлы для удаления из индекса:")
    for file in sorted(files_found):
        print(f"  • {file}")

    confirm = input(f"\n❓ Удалить {len(ids_to_delete)} чанков из индекса? (y/N): ")
    if confirm.lower() == 'y':
        vectorstore.delete(ids_to_delete)
        print(f"✅ Удалено {len(ids_to_delete)} чанков из индекса")
        vectorstore.persist()
        print("💾 Изменения сохранены")
    else:
        print("⏭️ Операция отменена")

def get_collection_stats(vectorstore):
    """Получает статистику по коллекции"""
    try:
        collection_data = vectorstore.get()
        if collection_data and 'ids' in collection_data:
            ids = collection_data['ids']
            metadatas = collection_data.get('metadatas', [])

            # Подсчитываем уникальные файлы
            unique_files = set()
            for meta in metadatas:
                if meta and 'source' in meta:
                    unique_files.add(meta['source'])

            return {
                'total_chunks': len(ids),
                'unique_files': len(unique_files),
                'chunk_ids': ids[:5] if ids else []  # первые 5 ID для примера
            }
    except Exception as e:
        print(f"⚠️ Не удалось получить статистику: {e}")
    return None

def search_index(query, n_results=5):
    """Поиск по индексу и показ результатов"""
    print("="*60)
    print(f"🔍 ПОИСК ПО ИНДЕКСУ: '{query}'")
    print("="*60)

    # Загружаем эмбеддинги
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    # Подключаемся к ChromaDB
    chroma_path = Path(config.CHROMA_DIR)
    if not chroma_path.exists():
        print("❌ Индекс не найден. Сначала выполните индексацию: python ingest.py")
        return

    vectorstore = Chroma(
        collection_name="cosmology_docs",
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR)
    )

    # Получаем метрику поиска
    try:
        collection_metadata = vectorstore._collection.metadata
        metric = collection_metadata.get('hnsw:space', 'l2') if collection_metadata else 'l2'
    except:
        metric = 'l2'

    metric_display = metric.upper()

    print(f"\n📊 Всего чанков в индексе: {vectorstore._collection.count()}")
    print(f"📏 Метрика поиска: {metric_display}")
    print(f"\n🔎 Поиск {n_results} наиболее релевантных чанков...\n")

    # Выполняем поиск
    results = vectorstore.similarity_search_with_score(query, k=n_results)

    if not results:
        print("❌ Ничего не найдено по запросу '{}'".format(query))
        return

    for i, (doc, score) in enumerate(results, 1):
        print(f"\n--- РЕЗУЛЬТАТ {i} (релевантность: {score:.4f}, метрика поиска: {metric_display}) ---")

        # Источник
        source = doc.metadata.get('source', 'Неизвестно')
        print(f"📁 Источник: {source}")

        # Заголовок
        title = doc.metadata.get('title', 'Без заголовка')
        print(f"📑 Заголовок: {title}")

        # Дата индексации
        indexed_at = doc.metadata.get('indexed_at', None)
        if indexed_at:
            time_str = time.strftime('%Y-%m-%d %H:%M', time.localtime(indexed_at))
            print(f"📅 Индексирован: {time_str}")

        # Информация о чанке
        chunk_index = doc.metadata.get('chunk_index', '?')
        total_chunks = doc.metadata.get('total_chunks', '?')
        if isinstance(chunk_index, int):
            print(f"📄 Чанк {chunk_index + 1} из {total_chunks}")
        else:
            print(f"📄 Чанк {chunk_index} из {total_chunks}")

        # Текст чанка
        print(f"\n📝 Текст:")
        print(doc.page_content)
        print("-" * 60)

    print(f"\n✅ Найдено {len(results)} чанков по запросу '{query}'")

def index_documents(data_dir=None):
    """Основная функция индексации с таймерами"""
    total_start = time.time()

    if data_dir is None:
        data_dir = config.DATA_DIR

    print("="*60)
    print("🚀 ЗАПУСК ИНДЕКСАЦИИ")
    print("="*60)
    print(f"📁 Директория с документами: {data_dir}")
    print(f"💾 Директория для ChromaDB: {config.CHROMA_DIR}")
    print(f"📏 Размер чанка: {config.CHUNK_SIZE}")
    print(f"🔗 Перекрытие чанков: {config.CHUNK_OVERLAP}")
    print("="*60)

    # Загружаем документы
    load_start = time.time()
    docs = load_documents(data_dir)
    load_time = time.time() - load_start
    print(f"✅ Загрузка документов: {load_time:.2f} сек")

    if not docs:
        print("❌ Нет документов для индексации")
        return

    # Разбиваем на чанки
    split_start = time.time()
    chunks = split_documents(docs)
    split_time = time.time() - split_start
    print(f"✅ Разбивка на чанки: {split_time:.2f} сек")

    # Создаём эмбеддинги
    embed_start = time.time()
    embeddings = create_embeddings()
    embed_time = time.time() - embed_start
    print(f"✅ Загрузка эмбеддингов: {embed_time:.2f} сек")

    # Сохраняем в ChromaDB
    db_start = time.time()
    print("💾 Сохранение в ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(config.CHROMA_DIR),
        collection_name="cosmology_docs"
    )
    db_time = time.time() - db_start
    print(f"✅ Сохранение в ChromaDB: {db_time:.2f} сек")

    total_time = time.time() - total_start

    print("="*60)
    print("✅ ИНДЕКСАЦИЯ ЗАВЕРШЕНА")
    print("📊 Статистика:")
    print(f"   • Файлов: {len(docs)}")
    print(f"   • Чанков: {len(chunks)}")
    print(f"   • Модель эмбеддингов: {config.EMBEDDING_MODEL_NAME}")
    print(f"   • ChromaDB: {config.CHROMA_DIR}")
    print(f"\n⏱️  Время выполнения:")
    print(f"   • Загрузка документов: {load_time:.2f} сек")
    print(f"   • Разбивка на чанки: {split_time:.2f} сек")
    print(f"   • Загрузка эмбеддингов: {embed_time:.2f} сек")
    print(f"   • Сохранение в ChromaDB: {db_time:.2f} сек")
    print(f"   • ВСЕГО: {total_time:.2f} сек")
    print("="*60)

    return vectorstore

def show_index_info():
    """Показывает информацию о текущем индексе с измерением времени"""
    print("="*60)
    print("📊 ИНФОРМАЦИЯ О СИСТЕМЕ")
    print("="*60)

    # Время начала
    total_start = time.time()

    # Базовая информация
    print(f"📁 Директория данных по умолчанию: {config.DATA_DIR}")
    print(f"💾 ChromaDB директория: {config.CHROMA_DIR}")
    print(f"📏 Размер чанка: {config.CHUNK_SIZE}")
    print(f"🔗 Перекрытие чанков: {config.CHUNK_OVERLAP}")
    print(f"🤖 Модель эмбеддингов: {config.EMBEDDING_MODEL_NAME}")

    # Загрузка эмбеддингов (с таймером)
    print("\n🔄 Загрузка модели эмбеддингов...")
    embed_start = time.time()

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    embed_time = time.time() - embed_start
    print(f"   ✅ Модель эмбеддингов загружена за {embed_time:.2f} сек")

    # Проверка существования индекса
    chroma_path = Path(config.CHROMA_DIR)
    if chroma_path.exists():
        try:
            # Подключение к ChromaDB (с таймером)
            print("🔄 Подключение к ChromaDB...")
            db_start = time.time()

            vectorstore = Chroma(
                collection_name="cosmology_docs",
                embedding_function=embeddings,
                persist_directory=str(config.CHROMA_DIR)
            )

            db_time = time.time() - db_start
            print(f"   ✅ Подключение к ChromaDB за {db_time:.2f} сек")

            # Получение данных (с таймером)
            print("🔄 Получение данных из индекса...")
            get_start = time.time()

            collection_data = vectorstore.get()

            get_time = time.time() - get_start
            print(f"   ✅ Данные получены за {get_time:.2f} сек")

            if collection_data and 'ids' in collection_data:
                ids = collection_data['ids']
                metadatas = collection_data.get('metadatas', [])

                print(f"\n📊 Текущий индекс:")
                print(f"   • Статус: ✅ активен")
                print(f"   • Всего чанков: {len(ids)}")

                if metadatas:
                    # Собираем статистику по файлам
                    file_stats = {}
                    for meta in metadatas:
                        if meta:
                            source = meta.get('source', 'unknown')
                            if source not in file_stats:
                                file_stats[source] = {
                                    'chunks': 0,
                                    'title': meta.get('title', 'N/A')
                                }
                            file_stats[source]['chunks'] += 1

                    print(f"   • Уникальных файлов: {len(file_stats)}")
                    print(f"\n   📁 Файлы в индексе:")
                    for source, stats in list(file_stats.items())[:5]:
                        print(f"      • {source}: {stats['chunks']} чанков (тема: {stats['title']})")
                    if len(file_stats) > 5:
                        print(f"      • ... и ещё {len(file_stats) - 5} файлов")

                    # Показываем пример метаданных первого чанка
                    if metadatas[0]:
                        print(f"\n   📋 Пример метаданных чанка:")
                        for key, value in list(metadatas[0].items())[:8]:
                            if key != 'preview':
                                print(f"      • {key}: {value}")
            else:
                print(f"\n📊 Текущий индекс: пуст")

        except Exception as e:
            db_time = time.time() - db_start if 'db_start' in locals() else 0
            print(f"\n📊 Текущий индекс: ⚠️ ошибка доступа ({e})")
    else:
        print(f"\n📊 Текущий индекс: ❌ не существует")

    # Общее время
    total_time = time.time() - total_start
    print("="*60)
    print(f"✅ Информация получена за {total_time:.2f} сек")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description='Управление индексацией документов для RAG')
    parser.add_argument('--clear', nargs='?', const=True, default=False,
                       help='Очистить индекс. Если указано имя директории - очищает только её, иначе всю базу')
    parser.add_argument('--dir', type=str, help='Директория с .md файлами (относительно /app/data)')
    parser.add_argument('--info', action='store_true', help='Показать информацию о текущем индексе')
    parser.add_argument('--query', '-q', type=str, help='Поисковый запрос к индексу (показать найденные чанки)')
    parser.add_argument('--n-results', type=int, default=5, help='Количество результатов для поиска (по умолчанию 5)')

    args = parser.parse_args()

    if args.info:
        show_index_info()
        return

    if args.query:
        search_index(args.query, args.n_results)
        return

    # Флаг, нужно ли выполнять индексацию
    should_index = True

    # Обработка очистки
    if args.clear is not False:  # --clear указан
        if args.clear is True:  # просто --clear без аргумента
            clear_chroma_db()  # полная очистка
            # После полной очистки база пуста, можно индексировать
        else:  # --clear с именем директории
            # Очищаем конкретную директорию
            clear_chroma_db(args.clear)

            # Если не указана --dir для индексации, используем ту же директорию
            if not args.dir:
                args.dir = args.clear
                print(f"📂 Автоматически выбрана директория для индексации: {args.dir}")

    # Определяем директорию для индексации
    data_dir = config.DATA_DIR
    if args.dir:
        data_dir = str(Path(config.DATA_DIR) / args.dir)
        print(f"📂 Индексация поддиректории: {args.dir}")
    else:
        # Если не указана директория, но была очистка без --dir,
        # индексируем всю базу
        if args.clear is True:  # полная очистка
            print("📂 Полная индексация всех документов")
        else:
            # Если просто запустили без аргументов - индексируем всё
            print("📂 Индексация всех документов из DATA_DIR")

    # Запускаем индексацию
    index_documents(data_dir)

if __name__ == "__main__":
    try:
        main()
    finally:
        import os
        os._exit(0)
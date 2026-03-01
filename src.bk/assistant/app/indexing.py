"""
Модуль для создания и работы с векторным индексом
Поддерживает .md файлы, сохраняет чанки в processed
"""

import os
import pickle
import json
import logging
from pathlib import Path
from typing import List, Dict, Any
import time
import csv

import numpy as np
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
import faiss

from config import settings

logger = logging.getLogger(__name__)

class VectorIndexBuilder:
    """Создатель векторного индекса"""

    def __init__(self):
        # Конфигурация из settings
        self.embedding_model_name = settings.embedding_model
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap
        self.data_dir = Path(settings.data_dir)
        self.processed_dir = Path(settings.processed_dir)
        self.vector_store_dir = Path(settings.vector_store_dir)

        # LangChain text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "]
        )

        logger.info(f"Инициализирован VectorIndexBuilder")
        logger.info(f"Модель: {self.embedding_model_name}")
        logger.info(f"Размерность эмбеддингов: {self.embedding_dim}")

    def load_documents(self) -> List[Dict[str, Any]]:
        """Загружает документы из директории"""
        documents = []

        if not self.data_dir.exists():
            logger.error(f"Директория не найдена: {self.data_dir}")
            return documents

        # Поддерживаемые форматы
        for ext in ['.md', '.txt']:
            for file_path in self.data_dir.glob(f"*{ext}"):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()

                    if content.strip():
                        documents.append({
                            'content': content,
                            'source': str(file_path),
                            'file_name': file_path.name,
                            'file_ext': ext,
                            'file_size': len(content)
                        })
                        logger.info(f"✓ Загружен файл: {file_path.name}")

                except Exception as e:
                    logger.error(f"✗ Ошибка загрузки {file_path.name}: {e}")

        logger.info(f"Всего загружено документов: {len(documents)}")
        return documents

    def split_documents(self, documents: List[Dict]) -> List[Dict]:
        """Разделяет документы на чанки"""
        all_chunks = []

        # Создаем директорию processed
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        for doc in documents:
            try:
                # Используем LangChain для разделения
                text_chunks = self.text_splitter.split_text(doc['content'])

                for i, chunk_text in enumerate(text_chunks):
                    chunk_id = f"{Path(doc['file_name']).stem}_chunk_{i}"

                    chunk = {
                        'id': chunk_id,
                        'text': chunk_text,
                        'source_file': doc['source'],
                        'file_name': doc['file_name'],
                        'file_ext': doc['file_ext'],
                        'chunk_index': i,
                        'total_chunks': len(text_chunks),
                        'word_count': len(chunk_text.split()),
                        'char_count': len(chunk_text),
                        'processed_at': time.strftime("%Y-%m-%d %H:%M:%S")
                    }

                    all_chunks.append(chunk)

                logger.debug(f"Файл {doc['file_name']} -> {len(text_chunks)} чанков")

            except Exception as e:
                logger.error(f"Ошибка обработки {doc['file_name']}: {e}")

        # Сохраняем чанки
        self._save_processed_chunks(all_chunks)

        logger.info(f"Создано чанков: {len(all_chunks)}")
        return all_chunks

    def _save_processed_chunks(self, chunks: List[Dict]):
        """Сохраняет чанки в processed директорию"""
        try:
            # Сохраняем в JSON
            processed_file = self.processed_dir / "chunks.json"
            with open(processed_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'chunks': chunks,
                    'total': len(chunks),
                    'created_at': time.strftime("%Y-%m-%d %H:%M:%S"),
                    'config': {
                        'chunk_size': self.chunk_size,
                        'chunk_overlap': self.chunk_overlap,
                        'model': self.embedding_model_name
                    }
                }, f, ensure_ascii=False, indent=2)

            logger.info(f"Чанки сохранены в {self.processed_dir}/")

        except Exception as e:
            logger.error(f"Ошибка сохранения чанков: {e}")

    def build_index(self) -> Dict:
        """Создает векторный индекс"""
        start_time = time.time()

        print("=" * 60)
        print("СОЗДАНИЕ ВЕКТОРНОГО ИНДЕКСА")
        print("=" * 60)

        # 1. Загрузка документов
        print("🔍 Загрузка документов...")
        documents = self.load_documents()

        if not documents:
            print("❌ Нет документов для индексации")
            return None

        print(f"   Загружено файлов: {len(documents)}")

        # 2. Разделение на чанки
        print("✂️  Разделение на чанки...")
        chunks = self.split_documents(documents)

        # 3. Генерация эмбеддингов
        print("🧠 Генерация эмбеддингов...")
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=32
        )

        # 4. Создание FAISS индекса
        print("🔧 Создание FAISS индекса...")
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(embeddings.astype('float32'))

        # 5. Сохранение
        print("💾 Сохранение индекса...")
        self.vector_store_dir.mkdir(exist_ok=True)

        # FAISS индекс
        faiss.write_index(index, str(self.vector_store_dir / "index.faiss"))

        # Метаданные
        metadata = {
            'chunks': chunks,
            'config': {
                'model': self.embedding_model_name,
                'embedding_dim': self.embedding_dim,
                'chunk_size': self.chunk_size,
                'chunk_overlap': self.chunk_overlap,
                'total_chunks': len(chunks),
                'created_at': time.strftime("%Y-%m-%d %H:%M:%S")
            },
            'embeddings_shape': embeddings.shape
        }

        with open(self.vector_store_dir / "metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)

        # Также сохраняем в JSON для читаемости
        json_metadata = metadata.copy()
        # Укорачиваем тексты для JSON
        for chunk in json_metadata['chunks']:
            if len(chunk['text']) > 500:
                chunk['text'] = chunk['text'][:500] + "..."

        with open(self.vector_store_dir / "metadata.json", 'w', encoding='utf-8') as f:
            json.dump(json_metadata, f, ensure_ascii=False, indent=2)

        # Статистика
        total_time = time.time() - start_time
        total_words = sum(chunk['word_count'] for chunk in chunks)

        print("\n" + "=" * 60)
        print("✅ ИНДЕКС УСПЕШНО СОЗДАН!")
        print("=" * 60)
        print(f"📊 СТАТИСТИКА:")
        print(f"   • Файлов: {len(documents)}")
        print(f"   • Чанков: {len(chunks)}")
        print(f"   • Всего слов: {total_words:,}")
        print(f"   • Размерность: {self.embedding_dim}")
        print(f"   • Время создания: {total_time:.1f} сек")
        print(f"   • Директория: {self.vector_store_dir}/")
        print("=" * 60)

        return metadata

class VectorIndexManager:
    """Менеджер для работы с векторным индексом"""

    def __init__(self):
        self.vector_store_dir = Path(settings.vector_store_dir)
        self.index = None
        self.metadata = None
        self.embedding_model = None

    def load_index(self) -> bool:
        """Загружает индекс из файла"""
        try:
            faiss_path = self.vector_store_dir / "index.faiss"

            if not faiss_path.exists():
                logger.warning("FAISS индекс не найден")
                return False

            # Загружаем FAISS индекс
            self.index = faiss.read_index(str(faiss_path))

            # Загружаем метаданные
            metadata_path = self.vector_store_dir / "metadata.pkl"
            if metadata_path.exists():
                with open(metadata_path, 'rb') as f:
                    self.metadata = pickle.load(f)

            # Инициализируем модель эмбеддингов
            if self.metadata:
                model_name = self.metadata['config']['model']
                self.embedding_model = SentenceTransformer(model_name)

            logger.info(f"Индекс загружен: {self.index.ntotal} векторов")
            return True

        except Exception as e:
            logger.error(f"Ошибка загрузки индекса: {e}")
            return False

    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Ищет похожие чанки"""
        if not self.index or not self.embedding_model:
            if not self.load_index():
                return []

        # Генерируем эмбеддинг для запроса
        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True
        ).astype('float32')

        # Ищем в индексе
        distances, indices = self.index.search(
            query_embedding,
            min(k, self.index.ntotal)
        )

        # Формируем результаты
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < 0 or idx >= len(self.metadata['chunks']):
                continue

            chunk = self.metadata['chunks'][idx]
            results.append({
                'rank': i + 1,
                'chunk_id': chunk['id'],
                'text': chunk['text'],
                'source': chunk['file_name'],
                'similarity': float(distance),
                'metadata': {
                    'chunk_index': chunk['chunk_index'],
                    'total_chunks': chunk['total_chunks'],
                    'word_count': chunk['word_count']
                }
            })

        return results

    def get_info(self) -> Dict:
        """Возвращает информацию об индексе"""
        if not self.metadata:
            if not self.load_index():
                return {'status': 'not_found'}

        return {
            'status': 'loaded',
            'total_chunks': len(self.metadata['chunks']),
            'total_vectors': self.index.ntotal if self.index else 0,
            'config': self.metadata['config'],
            'sources': list(set(chunk['file_name'] for chunk in self.metadata['chunks']))
        }

index_manager = VectorIndexManager()
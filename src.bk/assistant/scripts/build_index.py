"""
Скрипт для создания векторного индекса
Поддерживает .md файлы
"""

import sys
import os
import logging
from pathlib import Path

# Добавляем путь к app
sys.path.insert(0, '/app')

from app.indexing import VectorIndexBuilder

def main():
    """Основная функция"""

    # Настройка логирования
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    print("=" * 60)
    print("СОЗДАНИЕ ВЕКТОРНОГО ИНДЕКСА БАЗЫ ЗНАНИЙ")
    print("=" * 60)

    # Создаем билдер
    builder = VectorIndexBuilder()

    # Проверяем наличие данных
    if not builder.data_dir.exists():
        print(f"❌ Директория с данными не найдена: {builder.data_dir}")
        print("\nСоздайте директорию и добавьте файлы:")
        print("  mkdir -p data/raw")
        print("  Добавьте .md или .txt файлы в data/raw/")
        return 1

    # Проверяем есть ли файлы
    files = list(builder.data_dir.glob("*.md")) + list(builder.data_dir.glob("*.txt"))
    if not files:
        print(f"❌ В директории нет .md или .txt файлов")
        print("Добавьте файлы в формате .md или .txt")
        return 1

    print(f"📁 Найдено файлов: {len(files)}")
    for file in files[:5]:
        print(f"  • {file.name}")
    if len(files) > 5:
        print(f"  • ... и еще {len(files) - 5} файлов")

    print(f"\n⚙️  Параметры:")
    print(f"   • Модель: {builder.embedding_model_name}")
    print(f"   • Размер чанка: {builder.chunk_size} слов")
    print(f"   • Перекрытие: {builder.chunk_overlap} слов")

    # Создаем индекс
    try:
        metadata = builder.build_index()

        if metadata:
            print("\n✅ ИНДЕКС УСПЕШНО СОЗДАН!")

            # Проверяем загрузку
            from app.indexing import index_manager
            if index_manager.load_index():
                print(f"\n🔍 Проверка поиска:")
                test_query = "Что такое искрица?"
                results = index_manager.search(test_query, k=1)
                if results:
                    print(f"   Тестовый запрос: '{test_query}'")
                    print(f"   Найден: {results[0]['source']} (схожесть: {results[0]['similarity']:.3f})")

            return 0
        else:
            print("❌ Не удалось создать индекс")
            return 1

    except Exception as e:
        print(f"❌ Ошибка при создании индекса: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
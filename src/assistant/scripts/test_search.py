#!/usr/bin/env python3
"""
Скрипт для тестирования поиска по векторному индексу
Запуск: python test_search.py
"""

import sys
import os
from pathlib import Path

# Добавляем путь к app
sys.path.insert(0, '/app')

from app.indexing import index_manager

def test_search_queries():
    """Тестирование поиска по разным запросам"""

    print("🔍 ТЕСТИРОВАНИЕ ПОИСКА ПО ВЕКТОРНОМУ ИНДЕКСУ")
    print("=" * 60)

    # Загружаем индекс
    print("1. Загрузка индекса...")
    if not index_manager.load_index():
        print("❌ Не удалось загрузить индекс!")
        print("   Убедитесь, что индекс был создан командой:")
        print("   python build_index.py")
        return False

    # Получаем информацию об индексе
    info = index_manager.get_info()
    print(f"✅ Индекс загружен:")
    print(f"   • Чанков: {info['total_chunks']}")
    print(f"   • Источники: {len(info['sources'])}")
    if info['sources']:
        for source in info['sources'][:3]:
            print(f"     - {source}")
        if len(info['sources']) > 3:
            print(f"     - ... и еще {len(info['sources']) - 3} файлов")

    print("\n" + "=" * 60)
    print("2. ТЕСТОВЫЕ ЗАПРОСЫ:")
    print("=" * 60)

    # Тестовые запросы (можете изменить под свои данные)
    test_queries = [
        "первоч",
        "зопсы",
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n📝 Запрос {i}: \"{query}\"")
        print("-" * 40)

        try:
            # Поиск
            results = index_manager.search(query, k=3)

            if not results:
                print("   ⚠️  Нет результатов")
                continue

            for j, result in enumerate(results, 1):
                score = result['similarity']
                source = result['source']
                text_preview = result['text'][:150].replace('\n', ' ')

                # Цветовая индикация релевантности
                if score > 0.7:
                    score_str = f"✅ {score:.3f}"
                elif score > 0.4:
                    score_str = f"🟡 {score:.3f}"
                else:
                    score_str = f"🔴 {score:.3f}"

                print(f"   {j}. Сходство: {score_str}")
                print(f"      Источник: {source}")
                print(f"      Текст: {text_preview}...")

        except Exception as e:
            print(f"   ❌ Ошибка: {e}")

    print("\n" + "=" * 60)
    print("3. ПРОДВИНУТОЕ ТЕСТИРОВАНИЕ:")
    print("=" * 60)

    # Интерактивный поиск
    while True:
        try:
            print("\n🎯 Введите запрос для поиска (или 'q' для выхода):")
            user_query = input("> ").strip()

            if user_query.lower() in ['q', 'quit', 'exit', 'выход']:
                print("Завершение тестирования...")
                break

            if not user_query:
                continue

            print(f"\n🔍 Поиск: \"{user_query}\"")
            results = index_manager.search(user_query, k=5)

            if not results:
                print("   ❌ Нет результатов")
                continue

            print(f"   Найдено результатов: {len(results)}")

            for i, result in enumerate(results, 1):
                score = result['similarity']
                source = result['source']
                chunk_id = result['chunk_id']
                text_preview = result['text'][:200].replace('\n', ' ')

                # Форматирование
                print(f"\n   {i}. 📄 {source} (чанк: {chunk_id})")
                print(f"      🔢 Сходство: {score:.3f}")
                print(f"      📝 Текст: {text_preview}...")

                # Дополнительная информация
                if 'metadata' in result:
                    meta = result['metadata']
                    print(f"      📊 Слов: {meta.get('word_count', 'N/A')}, "
                          f"Чанк {meta.get('chunk_index', 'N/A')}/{meta.get('total_chunks', 'N/A')}")

        except KeyboardInterrupt:
            print("\n\nЗавершение...")
            break
        except Exception as e:
            print(f"Ошибка: {e}")

    return True

def test_specific_search():
    """Тестирование конкретных сценариев поиска"""

    print("\n" + "=" * 60)
    print("4. ТЕСТИРОВАНИЕ РАЗНЫХ ПАРАМЕТРОВ ПОИСКА:")
    print("=" * 60)

    test_cases = [
        ("Поиск с k=1", "технологии", 1),
        ("Поиск с k=5", "разработка", 5),
        ("Поиск с k=10", "система", 10),
        ("Короткий запрос", "AI", 3),
        ("Длинный запрос", "Какие существуют методы обработки естественного языка и как они применяются?", 3),
    ]

    for test_name, query, k in test_cases:
        print(f"\n🧪 {test_name}:")
        print(f"   Запрос: \"{query}\"")
        print(f"   k={k}")

        results = index_manager.search(query, k=k)
        print(f"   Найдено: {len(results)} результатов")

        if results:
            best_score = max(r['similarity'] for r in results)
            worst_score = min(r['similarity'] for r in results)
            print(f"   Лучший score: {best_score:.3f}")
            print(f"   Худший score: {worst_score:.3f}")

def main():
    """Основная функция"""

    print("🚀 Запуск тестирования векторного поиска")
    print("=" * 60)

    try:
        # Тест 1: Основные запросы
        if not test_search_queries():
            return 1

        # Тест 2: Разные параметры поиска
#         test_specific_search()

        print("\n" + "=" * 60)
        print("🎉 ТЕСТИРОВАНИЕ ЗАВЕРШЕНО УСПЕШНО!")
        print("=" * 60)

        return 0

    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
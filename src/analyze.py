import pandas as pd

import re



try:
    df = pd.read_csv("data/reviews.csv")
    print("Файл успешно загружен")
except FileNotFoundError:
    print("Ошибка: файл data/reviews.csv не найден")
    exit()
except Exception as e:
    print(f"Ошибка при загрузке файла: {e}")
    exit()


print("\n=== ОСНОВНАЯ ИНФОРМАЦИЯ О ДАТАСЕТЕ ===")
print(f"Размер датасета: {df.shape}")
print(f"\nСтолбцы: {list(df.columns)}")
print(f"\nПервые 3 строки:\n{df.head(3)}")

print("\n=== ПРОВЕРКА КОДИРОВКИ И СТРУКТУРЫ ===")

if 'date\t\t\t\t\t\t\t\t\t\t\t\t\t' in df.columns:
    df.rename(columns={'date\t\t\t\t\t\t\t\t\t\t\t\t\t': 'date'}, inplace=True)
    print("Испорченное имя столбца 'date...' исправлено на 'date'")


print("\n=== ПРОПУСКИ В ДАННЫХ ===")
missing = df.isna().sum()
print(missing)
if missing.sum() > 0:
    print("ВНИМАНИЕ: обнаружены пропуски в данных!")
else:
    print("Пропуски не обнаружены")


print("\n=== СТАТИСТИКА ПО РЕЙТИНГАМ ===")
if 'rating' in df.columns:
    rating_counts = df['rating'].value_counts().sort_index()
    print(rating_counts)
    print(f"\nДиапазон рейтингов: от {df['rating'].min()} до {df['rating'].max()}")
else:
    print("Столбец 'rating' не найден в данных")


print("\n=== ПРОВЕРКА ТЕКСТОВЫХ ПОЛЕЙ ===")
text_columns = ['text', 'pros', 'cons']
for col in text_columns:
    if col in df.columns:
       
        empty_or_whitespace = df[col].isna() | (df[col].astype(str).str.strip() == '')
        print(f"Пустые или пробельные значения в '{col}': {empty_or_whitespace.sum()}")


print("\n=== ДУБЛИКАТЫ В ТЕКСТАХ ОТЗЫВОВ ===")
if 'text' in df.columns:
    duplicates_count = df['text'].duplicated().sum()
    print(f"Общее количество дубликатов текста: {duplicates_count}")

    
   
    if duplicates_count > 0:
        duplicated_mask = df['text'].duplicated(keep=False)
        duplicates_df = df[duplicated_mask].sort_values('text')
        conflict_duplicates = duplicates_df.groupby('text')['rating'].nunique() > 1
        conflict_count = conflict_duplicates.sum()
        print(f"Дубликаты с конфликтующими рейтингами: {conflict_count}")
        
        if conflict_count > 0:
            print("\nПримеры дубликатов с конфликтующими рейтингами:")
            conflicts = duplicates_df[duplicates_df['text'].isin(
                         conflict_duplicates[conflict_duplicates].index)]
            print(conflicts[['text', 'rating', 'review_id']].head(10))
else:
    print("Невозможно проверить дубликаты — столбец 'text' отсутствует")

print("\n=== СОЗДАНИЕ МЕТКИ ТОНАЛЬНОСТИ ===")
def create_sentiment_label(rating):
    """Создаёт метку тональности на основе рейтинга"""
    if pd.isna(rating):
        return 'unknown'
    rating = int(rating)
    if rating >= 4:
        return 'positive'
    elif rating == 3:
        return 'neutral'
    else:
        return 'negative'


if 'rating' in df.columns:
    df['label'] = df['rating'].apply(create_sentiment_label)
    print("Распределение созданных меток тональности:")
    print(df['label'].value_counts())
else:
    print("Не удалось создать метки тональности — отсутствует столбец 'rating'")


print("\n=== СТАТИСТИКА ПО ДЛИНЕ ТЕКСТА ===")
if 'text' in df.columns:
    
    df['text_length'] = df['text'].astype(str).str.len()
    valid_lengths = df['text_length'][df['text'].notna()]
    print(f"Средняя длина текста: {valid_lengths.mean():.2f}")
    print(f"Медиана длины текста: {valid_lengths.median()}")
    print(f"Мин. длина: {valid_lengths.min()}, Макс. длина: {valid_lengths.max()}")


print("\n=== АНАЛИЗ ЯЗЫКА ===")
def detect_language(text):
    """Определяет язык текста по кириллическим/латинским символам"""
    text = str(text)
    if any('а' <= c <= 'я' or 'А' <= c <= 'Я' for c in text):
        return 'русский'
    elif any('a' <= c <= 'z' or 'A' <= c <= 'Z' for c in text):
        return 'английский'
    else:
        return 'неопределённый'


if 'text' in df.columns:
    df['language'] = df['text'].apply(detect_language)
    lang_counts = df['language'].value_counts()
    print("Распределение языков в отзывах:")
    print(lang_counts)


print("\n=== КРАТКИЙ ОТЧЁТ ===")
print(f"- Всего записей: {len(df)}")
print(f"- Пропусков: {missing.sum()}")
if 'text' in df.columns:
    empty_texts = df['text'].isna() | (df['text'].astype(str).str.strip() == '')
    print(f"- Пустых текстов: {empty_texts.sum()}")
    print(f"- Дубликатов текста: {duplicates_count}")
if 'label' in df.columns:
    print(f"- Уникальных меток тональности: {len(df['label'].unique())}")

print(f"- Распределение рейтингов: {dict(df['rating'].value_counts().sort_index()) if 'rating' in df.columns else 'N/A'}")


print("\n=== СОХРАНЕНИЕ ОЧИЩЕННОГО ДАТАСЕТА ===")

output_path = "data/cleaned_reviews.csv"
df.to_csv(output_path, index=False, encoding='utf-8')
print(f"Очищенный датасет сохранён как {output_path}")


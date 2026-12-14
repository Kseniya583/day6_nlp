import re
import pandas as pd


df = pd.read_csv("data/cleaned_reviews.csv")

print("=== ДО ПРЕДОБРАБОТКИ ===")
print(f"Размер датасета: {df.shape}")
print(df[['text', 'label']].head(3))


if 'text_raw' not in df.columns:
    df['text_raw'] = df['text'].copy()

def normalize(text):
    """
    Осторожная нормализация текста:
    - приведение к нижнему регистру
    - замена «ё» на «е» (для унификации)
    - удаление URL
    - нормализация пробелов (несколько подряд → один)
    """
    text = str(text).lower().replace("ё", "е")
   
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["text"] = df["text"].fillna("").astype(str)


initial_count = len(df)
df = df[df["text"].str.strip().ne("")].copy()
removed_count = initial_count - len(df)
print(f"\nУдалено строк с пустым текстом: {removed_count}")


df["text_normalized"] = df["text"].map(normalize)

print("\n=== ПОСЛЕ НОРМАЛИЗАЦИИ ===")
print(f"Итоговый размер датасета: {df.shape}")


print("\n=== ДИАГНОСТИКА НОРМАЛИЗАЦИИ (примеры) ===")
sample = df[['text_raw', 'text', 'text_normalized']].head(10)
for idx, row in sample.iterrows():
    print(f"[{idx}] RAW:      {row['text_raw'][:150]}...")
    print(f"    ORIG:     {row['text'][:150]}...")
    print(f"    NORM:     {row['text_normalized'][:150]}...")
    print("-" * 60)


df['len_raw'] = df['text_raw'].astype(str).str.len()
df['len_norm'] = df['text_normalized'].astype(str).str.len()

print("\n=== СТАТИСТИКА ДЛИНЫ ТЕКСТА ===")
print(f"Средняя длина RAW:   {df['len_raw'].mean():.2f}")
print(f"Средняя длина NORM:  {df['len_norm'].mean():.2f}")
print(f"Разница (в среднем):  {df['len_raw'].mean() - df['len_norm'].mean():.2f} символов")


significant_reduction = df[(df['len_raw'] - df['len_norm']) > 50]
if len(significant_reduction) > 0:
    print(f"\nВнимание: у {len(significant_reduction)} строк длина сильно уменьшилась (>50 символов) — вероятно, содержали длинные URL.")
    print(significant_reduction[['text_raw', 'len_raw', 'len_norm']].head())
else:
    print("\nЗначительных сокращений длины текста не обнаружено.")


output_path = "data/preprocessed_reviews.csv"
df.to_csv(output_path, index=False, encoding='utf-8')
print(f"\nПредобработанный датасет сохранён как {output_path}")


print("\nДля дальнейших шагов (TF-IDF, LDA, обучение) используйте столбец: text_normalized")

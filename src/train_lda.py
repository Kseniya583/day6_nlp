import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib  # <-- ЭТОГО НЕ ХВАТАЛО

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation


input_path = "data/preprocessed_reviews.csv"
if not os.path.exists(input_path):
    raise FileNotFoundError(f"Файл {input_path} не найден. Сначала запустите src/preprocess.py")

df = pd.read_csv(input_path)
print("=== ЗАГРУЗКА ДАННЫХ ===")
print(f"Размер датасета: {df.shape}")

required_cols = ["text_normalized"]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Отсутствует обязательный столбец: {col}")

texts = df["text_normalized"].fillna("").astype(str)


topic_vectorizer = CountVectorizer(
    max_df=0.90,
    min_df=2,
    max_features=30000,
    ngram_range=(1, 1)  
)
X_bow = topic_vectorizer.fit_transform(texts)
terms = topic_vectorizer.get_feature_names_out()
print(f"\nРазмер матрицы BOW: {X_bow.shape}")
print(f"Словарь: {len(terms)} уникальных терминов")


ks = [4, 6, 8]
results = []

os.makedirs("reports", exist_ok=True)

for k in ks:
    print(f"\n=== ОБУЧЕНИЕ LDA: K = {k} ===")
    lda = LatentDirichletAllocation(
        n_components=k,
        max_iter=15,
        learning_method="batch",
        random_state=42,
        n_jobs=-1
    )
    doc_topics = lda.fit_transform(X_bow)
    perplexity = round(lda.perplexity(X_bow), 2)
    print(f"Perplexity (train): {perplexity}")

   
    topic_top_words = []
    for topic_id, weights in enumerate(lda.components_):
        top_idx = weights.argsort()[-10:][::-1]
        top_terms = [terms[idx] for idx in top_idx]
        topic_top_words.append(top_terms)
        print(f"Topic {topic_id}: {', '.join(top_terms)}")

    results.append({
        "k": k,
        "lda": lda,
        "doc_topics": doc_topics,
        "perplexity": perplexity,
        "top_words": topic_top_words
    })


print("\n=== ПРИМЕРЫ ДОКУМЕНТОВ ПО ТЕМАМ (K=6) ===")
best_result = next(r for r in results if r["k"] == 6)
lda_best = best_result["lda"]
doc_topics_best = best_result["doc_topics"]

for topic_id in range(best_result["k"]):
    top_doc_indices = doc_topics_best[:, topic_id].argsort()[::-1][:5]
    print(f"\n--- Topic {topic_id} (топ-5 документов) ---")
    for idx in top_doc_indices:
        text = df.iloc[idx]["text_normalized"][:200] + "..."
        score = doc_topics_best[idx, topic_id]
        true_label = df.iloc[idx]["label"]
        print(f"[score={score:.3f}, label={true_label}] {text}")


os.makedirs("models", exist_ok=True)
joblib.dump(topic_vectorizer, "models/lda_vectorizer.joblib")
joblib.dump(lda_best, "models/lda_model_k6.joblib")
print("Векторизатор и модель LDA (K=6) сохранены в models/")

doc_topics_df = pd.DataFrame(doc_topics_best, columns=[f"topic_{i}" for i in range(6)])
doc_topics_df["review_id"] = df["review_id"].reset_index(drop=True)
doc_topics_df.to_csv("reports/lda_topic_distribution.csv", index=False, encoding="utf-8")
print("Распределение тем по документам сохранено в reports/lda_topic_distribution.csv")

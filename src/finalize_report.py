import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import numpy as np

from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.linear_model import LogisticRegression


os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

input_path = "data/preprocessed_reviews.csv"
if not os.path.exists(input_path):
    raise FileNotFoundError(f"Файл {input_path} не найден. Сначала запустите src/preprocess.py")

df = pd.read_csv(input_path)
print("=== ЗАГРУЗКА ДАННЫХ ===")
print(f"Размер датасета: {df.shape}")


model_path = "models/tfidf_logreg.joblib"
lda_path = "models/lda_model_k6.joblib"
vectorizer_path = "models/lda_vectorizer.joblib"

if not os.path.exists(model_path):
    raise FileNotFoundError("Сначала запустите src/train_tfidf.py для обучения классификатора.")
if not os.path.exists(lda_path) or not os.path.exists(vectorizer_path):
    raise FileNotFoundError("Сначала запустите src/train_lda.py для обучения LDA.")

model = joblib.load(model_path)
lda = joblib.load(lda_path)
topic_vectorizer = joblib.load(vectorizer_path)


from sklearn.model_selection import train_test_split
X = df["text_normalized"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

pred = model.predict(X_test)


plt.figure(figsize=(6, 5), dpi=160)
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, pred, xticks_rotation=45, cmap="Blues"
)
plt.tight_layout()
cm_path = "reports/confusion_matrix.png"
plt.savefig(cm_path, dpi=160)
plt.close()
print(f"Матрица ошибок сохранена: {cm_path}")


terms = topic_vectorizer.get_feature_names_out()
n_topics = lda.components_.shape[0]
top_n = 10

fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=120)
axes = axes.ravel()

for topic_id in range(n_topics):
    weights = lda.components_[topic_id]
    top_idx = weights.argsort()[-top_n:][::-1]
    top_terms = [terms[i] for i in top_idx]
    top_weights = weights[top_idx]

    ax = axes[topic_id]
    bars = ax.barh(top_terms, top_weights, color="#4A90E2")
    ax.set_title(f"Topic {topic_id}")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.4)

  
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.002, bar.get_y() + bar.get_height()/2, f"{width:.3f}",
                va="center", fontsize=8, color="black")


for j in range(n_topics, len(axes)):
    fig.delaxes(axes[j])

plt.suptitle("Топ-10 слов по темам LDA (K=6) с весами", fontsize=14)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
topic_words_path = "reports/topic_words.png"
plt.savefig(topic_words_path, dpi=160)
plt.close()
print(f"График топ-слов по темам сохранён: {topic_words_path}")


summary_path = "reports/summary.txt"
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("=== ОТЧЁТ ПО ПРОЕКТУ DAY6-NLP (TF-IDF + LDA) ===\n\n")

    f.write("1. МЕТРИКИ КЛАССИФИКАТОРА (TF-IDF + LOGISTIC REGRESSION)\n")
    f.write(classification_report(y_test, pred, zero_division=0))

    f.write("\n2. БАЗОВАЯ МОДЕЛЬ (DUMMY MOST-FREQUENT)\n")
    from sklearn.dummy import DummyClassifier
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    f.write(classification_report(y_test, baseline.predict(X_test), zero_division=0))

    f.write("\n3. ПАРАМЕТРЫ LDA\n")
    f.write(f"K (число тем): {n_topics}\n")
    f.write(f"min_df: 2, max_df: 0.90, max_features: 30000, ngram_range: (1,1)\n")
    f.write(f"learning_method: batch, max_iter: 15, random_state: 42\n")

    f.write("\n4. ИНТЕРПРЕТАЦИЯ ТЕМ (рабочая)\n")
    for topic_id in range(n_topics):
        weights = lda.components_[topic_id]
        top_idx = weights.argsort()[-10:][::-1]
        top_terms = [terms[i] for i in top_idx]
        f.write(f"Topic {topic_id}: {', '.join(top_terms)}\n")
    f.write("\nПримечание: темы — интерпретируемые паттерны в корпусе, не объективные категории.\n")

    f.write("\n5. РЕШЕНИЯ И ОГРАНИЧЕНИЯ\n")
    f.write("- Стратифицированное разбиение train/test (test_size=0.25) для сохранения пропорций классов.\n")
    f.write("- class_weight='balanced' в LogisticRegression для компенсации дисбаланса классов.\n")
    f.write("- LDA обучен на BOW (не TF-IDF) — отдельный векторизатор для тематического моделирования.\n")
    f.write("- Топ-слова и примеры документов использовались для ручной валидации тем.\n")
    f.write("- Перплексия — вспомогательный критерий; финальный выбор K основан на семантической различимости тем.\n")
    f.write("- В отчёт не включены персональные данные и идентифицирующие тексты.\n")

    f.write("\n6. АРТЕФАКТЫ\n")
    f.write(f"- reports/confusion_matrix.png — матрица ошибок классификатора.\n")
    f.write(f"- reports/topic_words.png — топ-10 слов по темам LDA.\n")
    f.write(f"- reports/summary.txt — этот отчёт.\n")
    f.write(f"- models/tfidf_logreg.joblib — обученная модель классификации.\n")
    f.write(f"- models/lda_model_k6.joblib и lda_vectorizer.joblib — модель и векторизатор LDA.\n")

print(f"\nТекстовый отчёт сохранён: {summary_path}")

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import joblib


input_path = "data/preprocessed_reviews.csv"
if not os.path.exists(input_path):
    raise FileNotFoundError(f"Файл {input_path} не найден. Сначала запустите src/preprocess.py")

df = pd.read_csv(input_path)
print("=== ЗАГРУЗКА ДАННЫХ ===")
print(f"Размер датасета: {df.shape}")
print(f"Столбцы: {list(df.columns)}")

required_cols = ["text_normalized", "label"]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Отсутствует обязательный столбец: {col}")

X = df["text_normalized"]
y = df["label"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print(f"\nРазмер обучающей выборки: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Размер тестовой выборки: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
print("Распределение меток в train:", y_train.value_counts().sort_index())
print("Распределение меток в test:", y_test.value_counts().sort_index())


baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
y_pred_base = baseline.predict(X_test)

print("\n=== BASELINE (Most Frequent Class) ===")
print(classification_report(y_test, y_pred_base, zero_division=0))


model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        max_features=50000,
        lowercase=False
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs"
        
    ))
])

model.fit(X_train, y_train)
pred = model.predict(X_test)

print("\n=== LOGISTIC REGRESSION (TF-IDF) ===")
print(classification_report(y_test, pred, zero_division=0))


os.makedirs("reports", exist_ok=True)

disp = ConfusionMatrixDisplay.from_predictions(
    y_test, pred, xticks_rotation=45, cmap="Blues"
)
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png", dpi=160)
plt.close()
print("Матрица ошибок сохранена в reports/confusion_matrix.png")


errors = pd.DataFrame({
    "text": X_test.reset_index(drop=True),
    "true": y_test.reset_index(drop=True).values,
    "pred": pred
})
errors = errors[errors["true"] != errors["pred"]]

print(f"\nНайдено ошибок: {len(errors)} из {len(y_test)}")
if len(errors) > 0:
    print("\nПримеры ошибок (первые 12):")
    def truncate(s, length=120):
        s = str(s)
        return s[:length] + "..." if len(s) > length else s

    for idx, row in errors.head(12).iterrows():
        print(f"[{idx}] True: {row['true']} | Pred: {row['pred']}")
        print("Text:", truncate(row["text"]))
        print("-" * 60)
else:
    print("Ошибок нет (или их очень мало).")


print("\n=== ТОП-СЛОВА ПО КЛАССАМ ===")
tfidf = model.named_steps["tfidf"]
clf = model.named_steps["classifier"]
feature_names = tfidf.get_feature_names_out()

for i, class_name in enumerate(clf.classes_):
    coefs = clf.coef_[i]
    top_idx = coefs.argsort()[-10:][::-1]
    top_words = [feature_names[idx] for idx in top_idx]
    print(f"{class_name}: {top_words}")


os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/tfidf_logreg.joblib")
print("Модель сохранена в models/tfidf_logreg.joblib")

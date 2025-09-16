import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import os

# 1. Load dataset yang sudah ada jawaban
df = pd.read_csv("data/dataset.csv")  # Pastikan ada kolom: kalimat, intent, jawaban

# 2. Pisahkan fitur (X) dan label (y)
X = df["kalimat"]
y = df["intent"]

# 3. Vectorization (TF-IDF)
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_vectorized = vectorizer.fit_transform(X)

# 4. Train SVM Model
svm_model = SVC(kernel='linear', probability=True, C=1.0)
svm_model.fit(X_vectorized, y)

# 5. Simpan model dan vectorizer
os.makedirs("model", exist_ok=True)
with open("model/svm_model.pkl", "wb") as f:
    pickle.dump(svm_model, f)

with open("model/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

# 6. Simpan mapping intent-jawaban (opsional)
responses = df[['intent', 'jawaban']].drop_duplicates()
responses.to_csv("model/intent_responses.csv", index=False)

print("""
Pelatihan selesai!
- Model SVM disimpan di: model/svm_model.pkl
- Vectorizer disimpan di: model/vectorizer.pkl
- Mapping intent-jawaban disimpan di: model/intent_responses.csv
""")
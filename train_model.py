import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import matplotlib.pyplot as plt
import sys
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Download NLTK data (first time only)
nltk.download('punkt')
nltk.download('stopwords')

#load dataset
print("Loading dataset...")
# Try several common encodings to avoid UnicodeDecodeError from malformed bytes.
encodings_to_try = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
df = None
for enc in encodings_to_try:
    try:
        df = pd.read_csv("twitter_training.csv", encoding=enc)
        print(f"Loaded CSV with encoding: {enc}")
        break
    except UnicodeDecodeError:
        continue
    except Exception:
        continue
if df is None:
    df = pd.read_csv("twitter_training.csv", encoding="utf-8", errors="replace")
    print("Loaded CSV with utf-8 and errors='replace' (fallback)")

# Special-case: some Twitter datasets (e.g., Kaggle's) are header-less and have
# 6 columns: sentiment, id, date, query, user, text. If we detect that the
# currently-read frame appears to have the first row interpreted as headers
# (e.g., header strings look numeric), re-read with `header=None` and normalize.
if df.shape[1] == 6:
    first_col = str(df.columns[0])
    if first_col.isdigit() or not any(ch.isalpha() for ch in first_col):
        df = pd.read_csv("twitter_training.csv", encoding=enc if 'enc' in locals() else 'latin-1', header=None)
        df.columns = ["sentiment_raw", "tweet_id", "date", "query", "entity", "text"]
        try:
            df["sentiment"] = df["sentiment_raw"].astype(int).map({0: "negative", 4: "positive"})
        except Exception:
            df["sentiment"] = df["sentiment_raw"].astype(str)
        df = df[["tweet_id", "entity", "sentiment", "text"]]
        print("Interpreted CSV as 6-column Twitter dataset and normalized columns.")

if df.shape[1] == 4:
    df.columns = ["tweet_id", "entity", "sentiment", "text"]
else:
    print(f"CSV has {df.shape[1]} columns: {list(df.columns)}")
    # Attempt to infer text and sentiment columns using names and simple heuristics
    text_candidates = [c for c in df.columns if any(k in c.lower() for k in ("text", "tweet", "content", "message"))]
    if text_candidates:
        text_col = text_candidates[0]
    else:
        lengths = {c: df[c].astype(str).str.len().mean() for c in df.columns}
        text_col = max(lengths, key=lengths.get)

    sent_candidates = [c for c in df.columns if any(k in c.lower() for k in ("sent", "label", "rating", "polarity"))]
    if sent_candidates:
        sent_col = sent_candidates[0]
    else:
        uniq_counts = {c: df[c].nunique() for c in df.columns}
        # prefer a column with small number of unique values
        sent_col = min(uniq_counts, key=uniq_counts.get)

    new_df = pd.DataFrame()
    new_df["tweet_id"] = df.index.astype(str)
    new_df["entity"] = np.nan
    new_df["sentiment"] = df[sent_col].astype(str)
    new_df["text"] = df[text_col].astype(str)
    df = new_df

# Report missing values and duplicate rows before dropping NaNs so user can inspect them
missing_counts = df.isnull().sum()
print("Missing values per column:\n", missing_counts)
dup_count = df.duplicated().sum()
print(f"Duplicate rows: {dup_count}")

df = df.dropna()

print("Dataset Loaded Successfully")
print("Total Rows:", len(df))

# ----------------------------
# Visualizations
# ----------------------------
try:
    # Sentiment class distribution
    plt.figure(figsize=(6, 4))
    vc = df['sentiment'].value_counts()
    vc.plot(kind='bar', color=['#4c72b0', '#dd8452'])
    plt.title('Sentiment Distribution')
    plt.xlabel('Sentiment')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig('sentiment_distribution.png')
    plt.close()
    print('Saved sentiment distribution to sentiment_distribution.png')

    # Text length distribution (raw text)
    df['text_length'] = df['text'].astype(str).str.len()
    plt.figure(figsize=(6, 4))
    plt.hist(df['text_length'], bins=50, color='#4c72b0')
    plt.title('Text Length Distribution')
    plt.xlabel('Length (chars)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig('text_length_histogram.png')
    plt.close()
    print('Saved text length histogram to text_length_histogram.png')
except Exception as e:
    print('Could not create visualizations:', e)

# (Retrieval block moved below, after text cleaning)

# ----------------------------
# 3️⃣ Text Cleaning
# ----------------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    # Simple regex-based tokenization to avoid NLTK punkt dependency
    tokens = re.findall(r"\b[a-zA-Z]+\b", text)
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

print("Cleaning text...")
df["clean_text"] = df["text"].apply(clean_text)

# ----------------------------
# 4️⃣ Encode Labels
# ----------------------------
le = LabelEncoder()
df["sentiment_encoded"] = le.fit_transform(df["sentiment"])

print("Sentiment Classes:", le.classes_)

# ----------------------------
# 5️⃣ Train-Test Split
# ----------------------------
X = df["clean_text"]
y = df["sentiment_encoded"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 6️⃣ TF-IDF Vectorization
# ----------------------------
vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ----------------------------
# 7️⃣ Train Model
# ----------------------------
print("Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

print("Model Training Completed")

# ----------------------------
# 8️⃣ Evaluate Model
# ----------------------------
y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ----------------------------
# Retrieval-based Semantic Search (TF-IDF + Cosine Similarity)
# ----------------------------
print("Building retrieval index...")
# Use a TF-IDF vectorizer fitted on the whole cleaned corpus for retrieval
retr_vectorizer = TfidfVectorizer(max_features=5000)
corpus_texts = df['clean_text'].astype(str).tolist()
corpus_tfidf = retr_vectorizer.fit_transform(corpus_texts)
print("Retrieval index built (corpus size:", corpus_tfidf.shape[0], ")")

def semantic_search(query, top_k=5):
    q = clean_text(query)
    q_tfidf = retr_vectorizer.transform([q])
    cosine_similarities = linear_kernel(q_tfidf, corpus_tfidf).flatten()
    top_idxs = cosine_similarities.argsort()[-top_k:][::-1]
    results = []
    for idx in top_idxs:
        results.append({
            'tweet_id': df.iloc[idx]['tweet_id'],
            'text': df.iloc[idx]['text'],
            'sentiment': df.iloc[idx]['sentiment'],
            'score': float(cosine_similarities[idx])
        })
    return results

# Demo query (runs when script executed without interactive flag)
demo_query = "Why are people complaining about Microsoft?"
if '--interactive' in sys.argv:
    print("Entering interactive semantic search. Type 'exit' to quit.")
    while True:
        try:
            q = input('Query> ')
        except EOFError:
            break
        if not q or q.strip().lower() == 'exit':
            break
        res = semantic_search(q, top_k=5)
        for i, r in enumerate(res, 1):
            print(f"{i}. [{r['score']:.4f}] ({r['sentiment']}) {r['text']}")
else:
    print(f"Demo semantic search for: {demo_query}")
    demo_res = semantic_search(demo_query, top_k=5)
    for i, r in enumerate(demo_res, 1):
        print(f"{i}. [{r['score']:.4f}] ({r['sentiment']}) {r['text']}")
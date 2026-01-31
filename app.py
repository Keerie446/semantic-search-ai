import sys
try:
    from flask import Flask, render_template, request, jsonify
    import pandas as pd
    import numpy as np
    import re
    import os
    import nltk
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel
    import matplotlib.pyplot as plt
    import logging
    import traceback
    from collections import Counter
except ModuleNotFoundError as e:
    missing_pkg = e.name
    msg = f"Missing Python dependency: {missing_pkg}\n"
    msg += "Please either activate your virtualenv (e.g. `source venv/bin/activate`)\n"
    msg += "or install dependencies with:\n  pip install -r requirements.txt\n"
    msg += "If you prefer the system Python, run: `pip3 install -r requirements.txt`\n"
    print(msg)
    sys.exit(1)

# Ensure NLTK stopwords are available
try:
    from nltk.corpus import stopwords
    _ = stopwords.words('english')
except Exception:
    nltk.download('stopwords')
    from nltk.corpus import stopwords

app = Flask(__name__)
STATIC_DIR = os.path.join(os.path.dirname(__file__), 'static')
os.makedirs(STATIC_DIR, exist_ok=True)

# Retrieval configuration
RETRIEVAL_SCORE_THRESHOLD = 0.12  # min cosine similarity to consider a match related

# ---------- Data loading and preprocessing (similar to train_model.py) ----------
ENCODINGS = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
CSV_PATH = "twitter_training.csv"

print("Frontend: Loading dataset...")
_df = None
for enc in ENCODINGS:
    try:
        _df = pd.read_csv(CSV_PATH, encoding=enc)
        print(f"Frontend: Loaded CSV with encoding: {enc}")
        break
    except Exception:
        continue
if _df is None:
    _df = pd.read_csv(CSV_PATH, encoding='utf-8', errors='replace')
    print("Frontend: Loaded CSV with utf-8 errors='replace'")

# Handle 6-column Twitter Kaggle-like files
if _df.shape[1] == 6:
    first_col = str(_df.columns[0])
    if first_col.isdigit() or not any(ch.isalpha() for ch in first_col):
        _df = pd.read_csv(CSV_PATH, encoding=enc if 'enc' in locals() else 'latin-1', header=None)
        _df.columns = ["sentiment_raw", "tweet_id", "date", "query", "entity", "text"]
        try:
            _df["sentiment"] = _df["sentiment_raw"].astype(int).map({0: "negative", 4: "positive"})
        except Exception:
            _df["sentiment"] = _df["sentiment_raw"].astype(str)
        _df = _df[["tweet_id", "entity", "sentiment", "text"]]

if _df.shape[1] == 4:
    _df.columns = ["tweet_id", "entity", "sentiment", "text"]
else:
    # Fallback heuristics
    text_candidates = [c for c in _df.columns if any(k in c.lower() for k in ("text", "tweet", "content", "message"))]
    if text_candidates:
        text_col = text_candidates[0]
    else:
        lengths = {c: _df[c].astype(str).str.len().mean() for c in _df.columns}
        text_col = max(lengths, key=lengths.get)
    sent_candidates = [c for c in _df.columns if any(k in c.lower() for k in ("sent", "label", "rating", "polarity"))]
    if sent_candidates:
        sent_col = sent_candidates[0]
    else:
        uniq_counts = {c: _df[c].nunique() for c in _df.columns}
        sent_col = min(uniq_counts, key=uniq_counts.get)
    new_df = pd.DataFrame()
    new_df["tweet_id"] = _df.index.astype(str)
    new_df["entity"] = np.nan
    new_df["sentiment"] = _df[sent_col].astype(str)
    new_df["text"] = _df[text_col].astype(str)
    _df = new_df

# Basic cleanup
_df = _df.dropna()
print(f"Frontend: dataset size {_df.shape[0]}")

# Cleaning
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    tokens = re.findall(r"\b[a-zA-Z]+\b", text)
    tokens = [w for w in tokens if w not in stop_words]
    return " ".join(tokens)

print("Frontend: cleaning text (this may take a while)...")
_df['clean_text'] = _df['text'].apply(clean_text)

# Visualizations saved into static/
try:
    vc = _df['sentiment'].value_counts()
    plt.figure(figsize=(6, 4))
    vc.plot(kind='bar', color=['#4c72b0', '#dd8452'])
    plt.title('Sentiment Distribution')
    plt.xlabel('Sentiment')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'sentiment_distribution.png'))
    plt.close()

    _df['text_length'] = _df['text'].astype(str).str.len()
    plt.figure(figsize=(6, 4))
    plt.hist(_df['text_length'], bins=50, color='#4c72b0')
    plt.title('Text Length Distribution')
    plt.xlabel('Length (chars)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'text_length_histogram.png'))
    plt.close()
    print('Frontend: saved visualizations to static/')
except Exception as e:
    print('Frontend: could not save visualizations', e)

# Build retrieval index
print('Frontend: building TF-IDF retrieval index...')
retr_vectorizer = TfidfVectorizer(max_features=5000)
corpus_texts = _df['clean_text'].astype(str).tolist()
corpus_tfidf = retr_vectorizer.fit_transform(corpus_texts)
print('Frontend: retrieval index ready')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def semantic_search(query, top_k=5):
    # For consistency with the AJAX API which expects a dict with
    # `answer` and `results`, delegate to the summarizing search
    # implementation. This ensures both `/search` and `/api/search`
    # produce the same shape and avoid frontend mismatches.
    return semantic_search_with_summary(query, top_k=top_k)


def semantic_search_with_summary(query, top_k=5):
    """Return search results and a short extractive summary/answer for the query.
    Summary is built by taking top TF-IDF terms across the top-k documents and
    reporting the dominant sentiment.
    """
    q = clean_text(query)
    q_tfidf = retr_vectorizer.transform([q])
    cosine_similarities = linear_kernel(q_tfidf, corpus_tfidf).flatten()
    top_idxs = cosine_similarities.argsort()[-top_k:][::-1]

    results = []
    sentiments = []
    for idx in top_idxs:
        results.append({
            'tweet_id': _df.iloc[idx]['tweet_id'],
            'text': _df.iloc[idx]['text'],
            'sentiment': _df.iloc[idx]['sentiment'],
            'score': float(cosine_similarities[idx])
        })
        sentiments.append(str(_df.iloc[idx]['sentiment']))

    # Determine dominant sentiment
    if sentiments:
        vals, counts = np.unique(sentiments, return_counts=True)
        dom_sent = vals[np.argmax(counts)]
    else:
        dom_sent = None

    # Extract top terms from the top-k documents by summing TF-IDF weights
    try:
        submat = corpus_tfidf[top_idxs]
        if hasattr(retr_vectorizer, 'get_feature_names_out'):
            feature_names = retr_vectorizer.get_feature_names_out()
        else:
            feature_names = retr_vectorizer.get_feature_names()
        # sum tf-idf for each feature over the selected rows
        tfidf_sum = np.asarray(submat.sum(axis=0)).ravel()
        top_term_idxs = tfidf_sum.argsort()[-5:][::-1]
        top_terms = [feature_names[i] for i in top_term_idxs if tfidf_sum[i] > 0]
    except Exception:
        top_terms = []

    # Compose a short natural-language answer. If TF-IDF terms are empty,
    # fall back to an excerpt of the top matched tweet so the UI always shows
    # a meaningful reply.
    if top_terms and dom_sent is not None:
        terms_str = ', '.join(top_terms[:3])
        answer = f"Top tweets mention {terms_str}. Overall sentiment among matches is {dom_sent}."
    elif top_terms:
        answer = f"Top tweets mention {', '.join(top_terms[:3])}."
    else:
        if results:
            excerpt = results[0]['text']
            if len(excerpt) > 240:
                excerpt = excerpt[:237] + '...'
            if dom_sent is not None:
                answer = f"Top match: \"{excerpt}\" (sentiment: {dom_sent})"
            else:
                answer = f"Top match: \"{excerpt}\""
        else:
            answer = "No clear answer could be synthesized from top matches."

    return {
        'answer': answer,
        'results': results
    }


@app.route('/', methods=['GET'])
def index():
    try:
        # Compute lightweight summaries for the frontend: top hashtags, mentions, words,
        # and suggested question templates (same logic used in prior analysis scripts).
        texts = _df['text'].astype(str).fillna('').tolist()
        hashtag_re = re.compile(r"#(\w+)")
        mention_re = re.compile(r"@(\w+)")
        hashtags = Counter()
        mentions = Counter()
        word_counts = Counter()
        stopset = set(list(stopwords.words('english')))
        for t in texts:
            t_low = t.lower()
            for h in hashtag_re.findall(t_low):
                hashtags[h]+=1
            for m in mention_re.findall(t_low):
                mentions[m]+=1
            words = re.findall(r"\b[a-z]{2,}\b", t_low)
            for w in words:
                if w not in stopset:
                    word_counts[w]+=1

        top_hashtags = [h for h,c in hashtags.most_common(20)]
        top_mentions = [m for m,c in mentions.most_common(20)]
        top_words = [w for w,c in word_counts.most_common(40)]

        # Entities if present
        entities_col = None
        for c in _df.columns:
            if 'entity' in c.lower():
                entities_col = c
                break
        top_entities = []
        if entities_col is not None:
            top_entities = _df[entities_col].astype(str).value_counts().head(20).index.tolist()

        # Build suggested question templates
        suggestions = []
        for h in top_hashtags[:10]:
            suggestions.append(f"What's the sentiment around #{h}?")
        for m in top_mentions[:10]:
            suggestions.append(f"What are people saying to @{m}?")
        for w in top_words[:15]:
            suggestions.append(f"Are users complaining about {w}?")

        return render_template(
            'index.html',
            images=['sentiment_distribution.png', 'text_length_histogram.png'],
            top_hashtags=top_hashtags,
            top_mentions=top_mentions,
            top_words=top_words,
            top_entities=top_entities,
            suggestions=suggestions
        )
    except Exception:
        logger.error('Error rendering index', exc_info=True)
        return "Internal Server Error: could not render index. Check server logs.", 500


@app.route('/search', methods=['POST'])
def search():
    # Keep existing non-AJAX behavior for direct form POSTs
    try:
        q = request.form.get('query', '')
        k = int(request.form.get('k', 5))
        results = semantic_search(q, top_k=k)
        return render_template('index.html', images=['sentiment_distribution.png', 'text_length_histogram.png'], query=q, results=results)
    except Exception:
        logger.error('Error in /search', exc_info=True)
        return "Internal Server Error while processing search. Check server logs.", 500


@app.route('/api/search', methods=['POST'])
def api_search():
    try:
        data = request.get_json(force=True)
        q = data.get('query', '')
        k = int(data.get('k', 5))
        res = semantic_search_with_summary(q, top_k=k)
        # log top score for debugging when available
        logger.info('API search query="%s" k=%s', q, k)
        try:
            logger.info('API returning answer: %s', res.get('answer'))
        except Exception:
            logger.info('API returning non-dict response')
        return jsonify(res)
    except Exception:
        logger.error('Error in /api/search', exc_info=True)
        return jsonify({'answer': 'Internal server error', 'results': []}), 500


if __name__ == '__main__':
    # Allow overriding the port via environment variable or command-line flag
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, help='Port to run the Flask app on')
    args = parser.parse_args()

    port = args.port or os.environ.get('PORT') or 5000
    try:
        port = int(port)
    except Exception:
        port = 5000

    print(f"Starting Flask app on http://0.0.0.0:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)

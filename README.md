Flask frontend for TF-IDF semantic search over `twitter_training.csv`.

Quick start

1. Activate your venv.

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
python app.py
```

4. Open http://127.0.0.1:5000 in your browser. Enter queries to retrieve top matching tweets.

Notes

- On startup the app will load and preprocess the CSV, build TF-IDF index, and save two visualizations to `static/`.
- For large corpora this can take time; consider precomputing and persisting the vectorizer and corpus matrix for faster startup.

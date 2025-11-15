# ----------------- Imports -----------------
import pandas as pd
import numpy as np
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.porter import PorterStemmer
import pickle
from pathlib import Path

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

movies_path = DATA_DIR / "tmdb_5000_movies.csv"
credits_path = DATA_DIR / "tmdb_5000_credits.csv"

print("[INFO] Loading datasets...")
movies = pd.read_csv(movies_path)
credits = pd.read_csv(credits_path)

# Merge on common column 'title'
movies = movies.merge(credits, on='title')

# ----------------- Select useful features -----------------
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

# ----------------- Preprocessing helpers -----------------
def convert(obj):
    L = []
    try:
        for i in ast.literal_eval(obj):
            L.append(i['name'])
    except Exception:
        pass
    return L

def convert_cast(obj):
    L = []
    try:
        count = 0
        for i in ast.literal_eval(obj):
            if count < 3:
                L.append(i['name'])
                count += 1
            else:
                break
    except Exception:
        pass
    return L

def fetch_director(obj):
    L = []
    try:
        for i in ast.literal_eval(obj):
            if i.get('job') == 'Director':
                L.append(i['name'])
                break
    except Exception:
        pass
    return L

print("[INFO] Preprocessing...")
movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)
movies['cast'] = movies['cast'].apply(convert_cast)
movies['crew'] = movies['crew'].apply(fetch_director)

movies['overview'] = movies['overview'].fillna('')

movies['genres'] = movies['genres'].apply(lambda x: [i.replace(" ", "") for i in x])
movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(" ", "") for i in x])
movies['cast'] = movies['cast'].apply(lambda x: [i.replace(" ", "") for i in x])
movies['crew'] = movies['crew'].apply(lambda x: [i.replace(" ", "") for i in x])

movies['tags'] = (
    movies['overview'] + " " +
    movies['genres'].apply(lambda x: " ".join(x)) + " " +
    movies['keywords'].apply(lambda x: " ".join(x)) + " " +
    movies['cast'].apply(lambda x: " ".join(x)) + " " +
    movies['crew'].apply(lambda x: " ".join(x))
)

new_df = movies[['movie_id', 'title', 'tags']]

# ----------------- Text Preprocessing -----------------
ps = PorterStemmer()
def stem(text):
    return " ".join([ps.stem(i) for i in text.lower().split()])

new_df['tags'] = new_df['tags'].apply(stem)

# ----------------- Vectorization -----------------
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

# ----------------- Similarity Matrix -----------------
similarity = cosine_similarity(vectors)

# ----------------- Save Artifacts -----------------
print("[INFO] Saving artifacts to models/ ...")
with open(MODELS_DIR / 'movies.pkl', 'wb') as f:
    pickle.dump(new_df, f)
with open(MODELS_DIR / 'similarity.pkl', 'wb') as f:
    pickle.dump(similarity, f)

# Also save titles for front-end datalist
titles = new_df['title'].dropna().astype(str).tolist()
with open(MODELS_DIR / 'titles.json', 'w', encoding='utf-8') as f:
    import json
    json.dump(titles, f, ensure_ascii=False, indent=2)

print("[DONE] Model built successfully.")

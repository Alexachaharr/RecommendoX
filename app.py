import os
import sqlite3
from pathlib import Path
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash, g
import pickle, json
from werkzeug.security import generate_password_hash, check_password_hash

APP_NAME = "ReccomendoX"

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")

# Paths
MODELS_DIR = Path("models")
MOVIES_PKL = MODELS_DIR / "movies.pkl"
SIM_PKL = MODELS_DIR / "similarity.pkl"
TITLES_JSON = MODELS_DIR / "titles.json"

DB_PATH = Path("reccomendox.db")

# -------------------- Database (SQLite) --------------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()

def init_db():
    db = get_db()
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    db.commit()

with app.app_context():
    init_db()

# -------------------- Model artifacts --------------------
def load_artifacts():
    if not MOVIES_PKL.exists() or not SIM_PKL.exists():
        raise RuntimeError("Model files missing. Run `python build_model.py` first.")
    with open(MOVIES_PKL, "rb") as f:
        movies = pickle.load(f)
    with open(SIM_PKL, "rb") as f:
        similarity = pickle.load(f)
    if TITLES_JSON.exists():
        with open(TITLES_JSON, "r", encoding="utf-8") as f:
            titles = json.load(f)
    else:
        titles = movies['title'].dropna().astype(str).tolist()
    return movies, similarity, titles

movies, similarity, titles = load_artifacts()

# -------------------- Auth helpers --------------------
def login_required(view_func):
    from functools import wraps
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login", next=request.path))
        return view_func(*args, **kwargs)
    return wrapped

def get_current_user():
    if "user_id" not in session:
        return None
    db = get_db()
    row = db.execute("SELECT id, username FROM users WHERE id = ?", (session["user_id"],)).fetchone()
    return dict(row) if row else None

# -------------------- Recommender --------------------
def recommend(movie: str, k: int = 5):
    if movie not in movies['title'].values:
        return []
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    top = sorted(list(enumerate(distances)), key=lambda x: x[1], reverse=True)[1:k+1]
    results = []
    for idx, score in top:
        results.append({
            "title": str(movies.iloc[idx].title),
            "score": float(score)
        })
    return results

# -------------------- Routes: Auth --------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if not username or not password:
            flash("Please provide both username and password.", "warning")
            return redirect(url_for("login"))

        db = get_db()
        user = db.execute("SELECT id, username, password_hash FROM users WHERE username = ?", (username,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            nxt = request.args.get("next") or url_for("index")
            return redirect(nxt)
        flash("Invalid credentials.", "danger")
        return redirect(url_for("login"))
    return render_template("login.html", app_name=APP_NAME)

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        confirm  = request.form.get("confirm") or ""
        if not username or not password:
            flash("Username and password are required.", "warning")
            return redirect(url_for("register"))
        if password != confirm:
            flash("Passwords do not match.", "warning")
            return redirect(url_for("register"))

        db = get_db()
        try:
            db.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, generate_password_hash(password))
            )
            db.commit()
        except sqlite3.IntegrityError:
            flash("Username already taken.", "warning")
            return redirect(url_for("register"))

        flash("Registration successful. Please log in.", "success")
        return redirect(url_for("login"))
    return render_template("register.html", app_name=APP_NAME)

@app.get("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# -------------------- Routes: App --------------------
@app.route("/")
@login_required
def index():
    user = get_current_user()
    return render_template("index.html", titles=titles, app_name=APP_NAME, user=user)

@app.get("/api/recommend")
@login_required
def api_recommend():
    title = request.args.get("title", "").strip()
    k = request.args.get("k", "5").strip()
    try:
        k = max(1, min(20, int(k)))
    except ValueError:
        k = 5
    results = recommend(title, k=k)
    return jsonify({"query": title, "k": k, "results": results})

if __name__ == "__main__":
    # For production, set a strong SECRET_KEY and use a WSGI server
    app.run(debug=True)

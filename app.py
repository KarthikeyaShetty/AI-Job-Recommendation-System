
import os
import csv
import sqlite3
from pathlib import Path

from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash
)

from werkzeug.security import (
    generate_password_hash, check_password_hash
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- APPLICATION CONFIGURATION ----------------

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "development-secret-change-before-deploy"
)

DATABASE = Path(
    os.environ.get("DATABASE_PATH", str(BASE_DIR / "jobs.db"))
)

JOBS_FILE = BASE_DIR / "jobs.csv"

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get(
        "COOKIE_SECURE", "false"
    ).lower() == "true"
)


# ---------------- DATABASE ----------------

def get_db():

    DATABASE.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(DATABASE))
    conn.row_factory = sqlite3.Row

    return conn


def create_database():

    conn = get_db()

    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                name TEXT NOT NULL,

                email TEXT UNIQUE NOT NULL,

                password TEXT NOT NULL,

                skills TEXT DEFAULT '',

                location TEXT DEFAULT ''

            )
        """)

        conn.commit()

    finally:
        conn.close()


# ---------------- LOAD JOB DATA ----------------

def load_jobs():

    jobs = []

    if not JOBS_FILE.exists():
        raise FileNotFoundError(
            f"jobs.csv not found at {JOBS_FILE}"
        )

    with open(
        JOBS_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "title",
            "company",
            "location",
            "skills",
            "description",
            "apply_link"
        }

        if not reader.fieldnames or not required_columns.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                "jobs.csv must contain: "
                + ", ".join(sorted(required_columns))
            )

        for row in reader:

            job = {
                key: (row.get(key) or "").strip()
                for key in required_columns
            }

            if job["title"] and job["skills"]:
                jobs.append(job)

    return jobs


# ---------------- AI JOB RECOMMENDATION ----------------

def recommend_jobs(user_skills, user_location):

    jobs = load_jobs()

    if not jobs or not user_skills.strip():
        return []

    job_documents = []

    for job in jobs:

        document = " ".join([
            job["title"],
            job["skills"],
            job["description"]
        ])

        job_documents.append(document)

    user_document = user_skills.strip()

    documents = job_documents + [user_document]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    try:

        matrix = vectorizer.fit_transform(documents)

        similarities = cosine_similarity(
            matrix[-1],
            matrix[:-1]
        )[0]

    except ValueError:
        # Handles empty vocabulary or unusable text.
        return []

    recommendations = []

    for index, job in enumerate(jobs):

        score = float(similarities[index]) * 100

        # Location matching
        if (
            user_location.strip()
            and user_location.strip().casefold()
            in job["location"].casefold()
        ):
            score += 10

        score = min(round(score, 2), 99.0)

        job["match"] = score

        recommendations.append(job)

    recommendations.sort(
        key=lambda job: job["match"],
        reverse=True
    )

    return recommendations


# ---------------- HOME ----------------

@app.route("/")
def home():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    return redirect(url_for("login"))


# ---------------- REGISTER ----------------

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get("name", "").strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get("password", "")

        if not name or not email or "@" not in email:
            flash("Please enter a valid name and email.")
            return redirect(url_for("register"))

        if len(password) < 8:
            flash("Password must contain at least 8 characters.")
            return redirect(url_for("register"))

        conn = get_db()

        try:

            conn.execute(
                """
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
                """,
                (
                    name,
                    email,
                    generate_password_hash(password)
                )
            )

            conn.commit()

            flash("Registration successful! Please login.")

        except sqlite3.IntegrityError:

            flash("Email already registered.")

        finally:
            conn.close()

        return redirect(url_for("login"))

    return render_template("register.html")


# ---------------- LOGIN ----------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get("password", "")

        conn = get_db()

        try:

            user = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (email,)
            ).fetchone()

        finally:
            conn.close()

        if user and check_password_hash(
            user["password"], password
        ):

            session.clear()

            session["user_id"] = user["id"]

            return redirect(url_for("dashboard"))

        flash("Invalid email or password.")

    return render_template("login.html")


# ---------------- DASHBOARD ----------------

@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = get_db()

    try:

        user = conn.execute(
            "SELECT * FROM users WHERE id = ?",
            (session["user_id"],)
        ).fetchone()

        if user is None:

            session.clear()

            return redirect(url_for("login"))

        if request.method == "POST":

            skills = request.form.get(
                "skills", ""
            ).strip()

            location = request.form.get(
                "location", ""
            ).strip()

            conn.execute(
                """
                UPDATE users
                SET skills = ?, location = ?
                WHERE id = ?
                """,
                (
                    skills,
                    location,
                    session["user_id"]
                )
            )

            conn.commit()

            user = conn.execute(
                "SELECT * FROM users WHERE id = ?",
                (session["user_id"],)
            ).fetchone()

    finally:
        conn.close()

    recommendations = []

    if user["skills"].strip():

        try:

            recommendations = recommend_jobs(
                user["skills"],
                user["location"]
            )

        except (FileNotFoundError, ValueError) as error:

            app.logger.error("Job data error: %s", error)

            flash("Job data is unavailable. Please contact the administrator.")

    return render_template(
        "dashboard.html",
        user=user,
        jobs=recommendations
    )


# ---------------- LOGOUT ----------------

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# ---------------- START APPLICATION ----------------

create_database()


if __name__ == "__main__":

    debug_mode = os.environ.get(
        "FLASK_DEBUG", "false"
    ).lower() == "true"

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=debug_mode
    )

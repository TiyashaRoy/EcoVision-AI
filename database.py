
import sqlite3
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "database", "ecovision.db")


def get_connection():
    os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


def save_prediction(category, confidence):
    connection = get_connection()

    connection.execute(
        """
        INSERT INTO predictions (category, confidence)
        VALUES (?, ?)
        """,
        (category, confidence)
    )

    connection.commit()
    connection.close()


def get_all_predictions():
    connection = get_connection()

    rows = connection.execute(
        """
        SELECT id, category, confidence, created_at
        FROM predictions
        ORDER BY id DESC
        """
    ).fetchall()

    connection.close()
    return [dict(row) for row in rows]


def get_analytics():
    connection = get_connection()

    total = connection.execute(
        "SELECT COUNT(*) FROM predictions"
    ).fetchone()[0]

    categories = connection.execute(
        """
        SELECT category, COUNT(*) AS count
        FROM predictions
        GROUP BY category
        ORDER BY count DESC
        """
    ).fetchall()

    average = connection.execute(
        "SELECT AVG(confidence) FROM predictions"
    ).fetchone()[0]

    connection.close()

    return {
        "total_scans": total,
        "categories": [dict(row) for row in categories],
        "average_confidence": round(average or 0, 2)
    }

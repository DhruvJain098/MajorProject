import pymysql
import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

db_config = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DATABASE", "legal_AI"),
    "charset": "utf8mb4",
    "cursorclass": pymysql.cursors.Cursor  # Default
}

def init_pool():
    pass

class PyMySQLConnectionWrapper:
    """Wrapper to maintain compatibility with existing route code."""
    def __init__(self, conn):
        self.conn = conn

    def cursor(self, dictionary: bool = False, **kwargs):
        if dictionary:
            return self.conn.cursor(cursor=pymysql.cursors.DictCursor)
        return self.conn.cursor()

    def commit(self):
        self.conn.commit()

    def rollback(self):
        self.conn.rollback()

    def close(self):
        self.conn.close()

def get_connection():
    """Get a new database connection (no pooling for now)."""
    try:
        raw_conn = pymysql.connect(**db_config)
        return PyMySQLConnectionWrapper(raw_conn)
    except pymysql.Error as err:
        print(f"[ERROR] MySQL connection failed: {err}")
        raise

import json
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = "notebooklm_data.db"


class NotebookDB:
    """SQLite persistence layer for notebooks, sources, chats, notes, and studio outputs."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS notebooks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    overview_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    notebook_id INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    selected INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    notebook_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    notebook_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    note_type TEXT NOT NULL DEFAULT 'Note',
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.utcnow().isoformat(timespec="seconds")

    # ---------- Notebooks ----------
    def list_notebooks(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, overview_json, created_at, updated_at FROM notebooks ORDER BY updated_at DESC, id DESC"
            ).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["overview"] = json.loads(item["overview_json"]) if item["overview_json"] else None
                result.append(item)
            return result

    def create_notebook(self, title: str = "Untitled Notebook") -> int:
        now = self._now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO notebooks (title, overview_json, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (title.strip() or "Untitled Notebook", None, now, now),
            )
            return int(cur.lastrowid)

    def rename_notebook(self, notebook_id: int, new_title: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE notebooks SET title = ?, updated_at = ? WHERE id = ?",
                (new_title.strip() or "Untitled Notebook", self._now(), notebook_id),
            )

    def save_overview(self, notebook_id: int, overview: Optional[Dict[str, Any]]) -> None:
        payload = json.dumps(overview) if overview else None
        with self._connect() as conn:
            conn.execute(
                "UPDATE notebooks SET overview_json = ?, updated_at = ? WHERE id = ?",
                (payload, self._now(), notebook_id),
            )

    def delete_notebook(self, notebook_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM notebooks WHERE id = ?", (notebook_id,))

    # ---------- Sources ----------
    def list_sources(self, notebook_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, source_type, content, selected, created_at FROM sources WHERE notebook_id = ? ORDER BY id ASC",
                (notebook_id,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "source_type": r["source_type"],
                    "content": r["content"],
                    "selected": bool(r["selected"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def add_source(self, notebook_id: int, name: str, content: str, source_type: str = "file") -> int:
        now = self._now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO sources (notebook_id, name, source_type, content, selected, created_at) VALUES (?, ?, ?, ?, 1, ?)",
                (notebook_id, name, source_type, content, now),
            )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
            return int(cur.lastrowid)

    def set_source_selected(self, source_id: int, selected: bool) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE sources SET selected = ? WHERE id = ?", (1 if selected else 0, source_id))

    def set_all_sources_selected(self, notebook_id: int, selected: bool) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sources SET selected = ? WHERE notebook_id = ?",
                (1 if selected else 0, notebook_id),
            )

    def delete_source(self, source_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))

    # ---------- Messages ----------
    def list_messages(self, notebook_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, role, content, created_at FROM messages WHERE notebook_id = ? ORDER BY id ASC",
                (notebook_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_message(self, notebook_id: int, role: str, content: str) -> int:
        now = self._now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO messages (notebook_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (notebook_id, role, content, now),
            )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
            return int(cur.lastrowid)

    def clear_messages(self, notebook_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE notebook_id = ?", (notebook_id,))

    # ---------- Notes ----------
    def list_notes(self, notebook_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, note_type, content, created_at FROM notes WHERE notebook_id = ? ORDER BY id DESC",
                (notebook_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_note(self, notebook_id: int, title: str, content: str, note_type: str = "Note") -> int:
        now = self._now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO notes (notebook_id, title, note_type, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (notebook_id, title, note_type, content, now),
            )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
            return int(cur.lastrowid)

    def update_note(self, note_id: int, title: str, content: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE notes SET title = ?, content = ? WHERE id = ?", (title, content, note_id))

    def delete_note(self, note_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))

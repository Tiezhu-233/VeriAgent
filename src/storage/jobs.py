"""SQLite job queue for one service process. Compare attempt IDs before committing a result."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from src.data.manifest import fingerprint
from src.utils.config_loader import redact


class JobError(Exception):
    pass


class Jobs:
    def __init__(self, path, max_pending=64):
        self.path = Path(path)
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self.max_pending = max_pending
        with self.db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
              CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, owner TEXT, idem TEXT, digest TEXT, request TEXT,
                status TEXT, attempt TEXT, result TEXT, updated TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(owner,idem));
              CREATE TABLE IF NOT EXISTS events(job TEXT, attempt TEXT, step INTEGER, event TEXT,
                PRIMARY KEY(job,attempt,step));
              CREATE TABLE IF NOT EXISTS images(id TEXT PRIMARY KEY,owner TEXT,path TEXT);
            """)

    @contextmanager
    def db(self, write=False):
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            with con:
                if write:
                    con.execute("BEGIN IMMEDIATE")
                yield con
        finally:
            con.close()

    def recover(self):
        with self.db(True) as db:
            db.execute(
                "UPDATE jobs SET status='queued',attempt=NULL,updated=CURRENT_TIMESTAMP WHERE status='running'"
            )
            return [
                row[0]
                for row in db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY rowid")
            ]

    def submit(self, owner, key, request):
        digest = fingerprint(request)
        with self.db(True) as db:
            row = db.execute(
                "SELECT id,digest FROM jobs WHERE owner=? AND idem=?", (owner, key)
            ).fetchone()
            if row:
                if row["digest"] != digest:
                    raise JobError(409)
                return row["id"], False
            if (
                db.execute(
                    "SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')"
                ).fetchone()[0]
                >= self.max_pending
            ):
                raise JobError(429)
            job = uuid4().hex
            db.execute(
                "INSERT INTO jobs(id,owner,idem,digest,request,status) VALUES(?,?,?,?,?,'queued')",
                (job, owner, key, digest, json.dumps(request)),
            )
            return job, True

    def start(self, job):
        attempt = uuid4().hex
        with self.db(True) as db:
            cur = db.execute(
                "UPDATE jobs SET status='running',attempt=?,updated=CURRENT_TIMESTAMP WHERE id=? AND status='queued'",
                (attempt, job),
            )
            if not cur.rowcount:
                return None
            row = db.execute("SELECT owner,request FROM jobs WHERE id=?", (job,)).fetchone()
            return attempt, row["owner"], json.loads(row["request"])

    def active(self, job, attempt):
        with self.db() as db:
            return bool(
                db.execute(
                    "SELECT 1 FROM jobs WHERE id=? AND attempt=? AND status='running'",
                    (job, attempt),
                ).fetchone()
            )

    def add_event(self, job, attempt, event):
        with self.db(True) as db:
            db.execute(
                """INSERT OR IGNORE INTO events SELECT id,attempt,?,? FROM jobs
                       WHERE id=? AND attempt=? AND status='running'""",
                (event["step"], json.dumps(redact(event)), job, attempt),
            )

    def finish(self, job, attempt, result):
        with self.db(True) as db:
            return (
                db.execute(
                    """UPDATE jobs SET status=?,result=?,updated=CURRENT_TIMESTAMP
                     WHERE id=? AND attempt=? AND status='running'""",
                    (result["status"], json.dumps(redact(result)), job, attempt),
                ).rowcount
                == 1
            )

    def get(self, owner, job):
        with self.db() as db:
            row = db.execute(
                "SELECT status,attempt,result FROM jobs WHERE id=? AND owner=?", (job, owner)
            ).fetchone()
            if not row:
                raise JobError(404)
            return {
                "job_id": job,
                "status": row["status"],
                "attempt": row["attempt"],
                "result": json.loads(row["result"]) if row["result"] else None,
            }

    def cancel(self, owner, job):
        with self.db(True) as db:
            result = {"status": "cancelled", "verdict": None, "stop_reason": "cancel_requested"}
            db.execute(
                """UPDATE jobs SET status='cancelled',updated=CURRENT_TIMESTAMP,result=?
                       WHERE id=? AND owner=? AND status IN ('queued','running')""",
                (json.dumps(result), job, owner),
            )
        return self.get(owner, job)

    def events(self, owner, job, after, limit):
        attempt = self.get(owner, job)["attempt"]
        with self.db() as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT event FROM events WHERE job=? AND attempt=? AND step>? ORDER BY step LIMIT ?",
                    (job, attempt, after, limit),
                )
            ]

    def image(self, owner, key):
        with self.db() as db:
            row = db.execute(
                "SELECT path FROM images WHERE id=? AND owner=?", (key, owner)
            ).fetchone()
            if not row:
                raise JobError(404)
            return row["path"]

    def register(self, owner, key, path):
        with self.db(True) as db:
            db.execute("INSERT INTO images VALUES(?,?,?)", (key, owner, str(path)))

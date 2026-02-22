import sqlite3
import json
import logging
from contextlib import contextmanager

logger = logging.getLogger(__name__)

class BehaviorDB:
    def __init__(self, db_path="jail_reporter.db"):
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def get_conn(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self.get_conn() as conn:
            c = conn.cursor()
            # Videos table
            c.execute('''
                CREATE TABLE IF NOT EXISTS videos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT,
                    fps REAL,
                    frame_width INTEGER,
                    frame_height INTEGER,
                    duration REAL,
                    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            # Tracks table (one row per track per video)
            c.execute('''
                CREATE TABLE IF NOT EXISTS tracks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id INTEGER,
                    track_id INTEGER,
                    person_id INTEGER,
                    first_frame INTEGER,
                    last_frame INTEGER,
                    FOREIGN KEY(video_id) REFERENCES videos(id)
                )
            ''')
            # Behaviors table
            c.execute('''
                CREATE TABLE IF NOT EXISTS behaviors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER,
                    video_id INTEGER,
                    behavior_name TEXT,
                    start_frame INTEGER,
                    end_frame INTEGER,
                    duration INTEGER,
                    confidence REAL,
                    severity INTEGER,
                    FOREIGN KEY(track_id) REFERENCES tracks(id),
                    FOREIGN KEY(video_id) REFERENCES videos(id)
                )
            ''')
            # Incidents table
            c.execute('''
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id INTEGER,
                    incident_type TEXT,
                    severity INTEGER,
                    start_frame INTEGER,
                    end_frame INTEGER,
                    description TEXT,
                    involved_tracks TEXT,  -- JSON list
                    FOREIGN KEY(video_id) REFERENCES videos(id)
                )
            ''')
            conn.commit()
        logger.info("Database initialized.")

    def insert_video(self, filename, fps, width, height, duration):
        with self.get_conn() as conn:
            c = conn.cursor()
            c.execute('''
                INSERT INTO videos (filename, fps, frame_width, frame_height, duration)
                VALUES (?, ?, ?, ?, ?)
            ''', (filename, fps, width, height, duration))
            return c.lastrowid

    def insert_track(self, video_id, track_id, person_id, first_frame, last_frame):
        with self.get_conn() as conn:
            c = conn.cursor()
            c.execute('''
                INSERT INTO tracks (video_id, track_id, person_id, first_frame, last_frame)
                VALUES (?, ?, ?, ?, ?)
            ''', (video_id, track_id, person_id, first_frame, last_frame))
            return c.lastrowid

    def insert_behavior(self, track_id, video_id, behavior):
        with self.get_conn() as conn:
            c = conn.cursor()
            c.execute('''
                INSERT INTO behaviors (track_id, video_id, behavior_name, start_frame, end_frame, duration, confidence, severity)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (track_id, video_id, behavior['name'], behavior['start_frame'],
                  behavior['end_frame'], behavior['duration'], behavior['confidence'],
                  behavior['severity']))
            return c.lastrowid

    def insert_incident(self, video_id, incident_type, severity, start_frame, end_frame,
                        description, involved_tracks):
        with self.get_conn() as conn:
            c = conn.cursor()
            c.execute('''
                INSERT INTO incidents (video_id, incident_type, severity, start_frame, end_frame, description, involved_tracks)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (video_id, incident_type, severity, start_frame, end_frame,
                  description, json.dumps(involved_tracks)))
            return c.lastrowid
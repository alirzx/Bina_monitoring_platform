import os
import numpy as np


def load_face_database(db_dir: str):
    db = {}

    if not os.path.exists(db_dir):
        return db

    for file in os.listdir(db_dir):
        if file.endswith(".npy"):
            name = os.path.splitext(file)[0]
            path = os.path.join(db_dir, file)
            db[name] = np.load(path)

    return db

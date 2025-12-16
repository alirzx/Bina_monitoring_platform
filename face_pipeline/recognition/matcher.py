import numpy as np


def cosine_similarity(a, b):
    # a = a / np.linalg.norm(a)
    # b = b / np.linalg.norm(b)
    return np.dot(a, b)


def match_face(
    embedding: np.ndarray,
    database: dict,
    threshold: float
):
    best_name = None
    best_score = -1.0

    for name, emb_list in database.items():
        for ref in emb_list:
            score = cosine_similarity(embedding, ref)
            if score > best_score:
                best_score = score
                best_name = name

    if best_score >= threshold:
        return best_name, float(best_score)

    return None, float(best_score)

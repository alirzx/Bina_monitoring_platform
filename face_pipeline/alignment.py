import numpy as np
import cv2

def align_face(face_img: np.ndarray, landmarks: np.ndarray, target_size: int = 112):
    """
    Align using 5 key landmarks
    (eyes, nose, mouth corners)
    """
    # standard 5-point template
    src = np.array([
        [30.2946, 51.6963],
        [65.5318, 51.5014],
        [48.0252, 71.7366],
        [33.5493, 92.3655],
        [62.7299, 92.2041]
    ], dtype=np.float32)

    if target_size == 112:
        src[:, 0] += 8.0

    dst = landmarks.astype(np.float32)
    M = cv2.estimateAffinePartial2D(dst, src, method=cv2.LMEDS)[0]
    aligned = cv2.warpAffine(face_img, M, (target_size, target_size))
    return aligned

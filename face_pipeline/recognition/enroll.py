import os
import cv2
import numpy as np
from face_pipeline.pipeline import FacePipeline
from face_pipeline.face_config import FacePipelineConfig


def enroll_identity(
    name: str,
    image_paths: list,
    db_dir: str = "face_db"
):
    os.makedirs(db_dir, exist_ok=True)
    print(f"[INFO] Initializing enrollment for ID '{name}' with {len(image_paths)} images")

    # Initialize FacePipeline
    config = FacePipelineConfig()
    config.use_cuda = False  # Force CPU for safety
    pipeline = FacePipeline(config)
    print(f"[INFO] FacePipeline initialized | device={'CUDA' if config.use_cuda else 'CPU'}")

    embeddings = []
    failed_images = []

    for img_path in image_paths:
        print(f"[DEBUG] Processing image: {img_path}")
        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARN] Cannot read image: {img_path}")
            failed_images.append(img_path)
            continue

        # Convert grayscale to BGR if needed
        if len(img.shape) == 2 or img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            print(f"[DEBUG] Converted grayscale to BGR: {img_path}")

        # Run face detection + recognition
        results = pipeline.process_frame(img)
        if len(results) == 0:
            print(f"[WARN] No face detected in {img_path}")
            failed_images.append(img_path)
            continue

        # Take the largest face
        face = max(results, key=lambda r: (r.bbox[2]-r.bbox[0])*(r.bbox[3]-r.bbox[1]))
        # Ensure embedding is a numpy array
        embedding_array = np.array(face.embedding, dtype=np.float32)
        embeddings.append(embedding_array)
        print(f"[OK] Face detected in {img_path}, embedding size: {embedding_array.shape}")

    if not embeddings:
        raise RuntimeError(f"No valid faces for enrollment. Failed images: {failed_images}")

    embeddings = np.asarray(embeddings, dtype=np.float32)
    save_path = os.path.join(db_dir, f"{name}.npy")

    # Append to existing embeddings if exists
    if os.path.exists(save_path):
        old = np.load(save_path)
        embeddings = np.vstack([old, embeddings])
        print(f"[INFO] Appended {len(embeddings)-len(old)} new embeddings to existing {len(old)} embeddings")

    np.save(save_path, embeddings)
    print(f"[OK] Enrolled {len(embeddings)} embeddings for ID '{name}'")
    if failed_images:
        print(f"[INFO] Images that failed detection for ID '{name}': {failed_images}")

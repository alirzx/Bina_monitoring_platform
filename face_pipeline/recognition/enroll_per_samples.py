import os
import glob
from face_pipeline.recognition.enroll import enroll_identity

SAMPLES_DIR = r"D:\hami_system_sharif\Jail_reporter\samples"
DB_DIR = r"D:\hami_system_sharif\Jail_reporter\face_db"

# Add all common image extensions
IMAGE_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.tif"]

def main():
    os.makedirs(DB_DIR, exist_ok=True)
    print(f"[INFO] Starting enrollment. Samples dir: {SAMPLES_DIR}, DB dir: {DB_DIR}")

    identities = sorted(os.listdir(SAMPLES_DIR))
    if not identities:
        print("[WARN] No identities found in samples directory!")
        return

    for identity in identities:
        id_dir = os.path.join(SAMPLES_DIR, identity)
        if not os.path.isdir(id_dir):
            print(f"[SKIP] {identity} is not a directory")
            continue

        # Collect all images with supported formats
        image_paths = []
        for ext in IMAGE_EXTENSIONS:
            image_paths.extend(glob.glob(os.path.join(id_dir, ext)))

        if not image_paths:
            print(f"[SKIP] No images for ID {identity}")
            continue

        print(f"[ENROLL] ID={identity}, number of images={len(image_paths)}")
        try:
            enroll_identity(
                name=identity,
                image_paths=image_paths,
                db_dir=DB_DIR
            )
        except RuntimeError as e:
            print(f"[ERROR] Enrollment failed for ID {identity}: {e}")

    print("[INFO] Enrollment process completed.")

if __name__ == "__main__":
    main()

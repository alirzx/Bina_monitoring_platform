import os
import cv2
import sys
import numpy as np

# Ensure the current directory is in sys.path for relative imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from face_pipeline.face_config import FacePipelineConfig
from face_pipeline.pipeline import FacePipeline


# --------------------------------------------------
# Unified Visualization: Detection + Recognition
# --------------------------------------------------
def draw_combined_results(img: np.ndarray, results: list) -> np.ndarray:
    """
    Draw bounding boxes with detection confidence, recognition identity,
    similarity score, and optional age/emotion on ONE image.
    """
    vis = img.copy()

    for r in results:
        x1, y1, x2, y2 = map(int, r.bbox)

        # Color logic
        if r.identity is not None:
            color = (0, 255, 0)   # recognized
        else:
            color = (0, 0, 255)   # unknown

        # Draw bounding box
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        y_offset = y1 - 10

        # Detection confidence
        det_label = f"Conf: {r.confidence:.2f}"
        cv2.putText(
            vis,
            det_label,
            (x1, max(y_offset, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )
        y_offset -= 18

        # Recognition label
        if r.identity is not None:
            rec_label = f"{r.identity} ({r.similarity:.2f})"
        else:
            rec_label = "Unknown"

        cv2.putText(
            vis,
            rec_label,
            (x1, max(y_offset, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

        # Optional extras (below box)
        extras = []
        if r.age is not None:
            extras.append(f"Age: {int(r.age)}")
        if r.emotion is not None:
            extras.append(f"{r.emotion.label}: {r.emotion.score:.2f}")

        if extras:
            cv2.putText(
                vis,
                " | ".join(extras),
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 0, 0),
                2
            )

    return vis


# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    # -----------------------
    # Initialize config
    # -----------------------
    config = FacePipelineConfig()
    config.use_cuda = False  # CPU for now

    # Initialize pipeline
    pipeline = FacePipeline(config)

    # -----------------------
    # Load image
    # -----------------------
    img_path = "test5.jpg"
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Failed to read image: {img_path}")

    # -----------------------
    # Run pipeline
    # -----------------------
    results = pipeline.process_frame(img)

    # -----------------------
    # Console output
    # -----------------------
    print(f"\nDetected {len(results)} face(s)")
    for i, r in enumerate(results, 1):
        print(f"[Face {i}]")
        print(f"  BBox: {r.bbox}")
        print(f"  Confidence: {r.confidence:.2f}")
        print(f"  Identity: {r.identity}")
        print(f"  Similarity: {r.similarity:.4f}")

    # -----------------------
    # Draw & save merged output
    # -----------------------
    annotated_img = draw_combined_results(img, results)

    base, ext = os.path.splitext(img_path)
    out_path = f"{base}_results{ext}"

    cv2.imwrite(out_path, annotated_img)
    print(f"[OK] Annotated result saved to: {out_path}")


if __name__ == "__main__":
    main()

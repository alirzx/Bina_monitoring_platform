import torch
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification
import logging

logger = logging.getLogger(__name__)

class HARModule:
    def __init__(self, model_name="prithivMLmods/Human-Action-Recognition", device=None):
        self.model_name = model_name
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.processor = AutoImageProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = SiglipForImageClassification.from_pretrained(model_name, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()
        # Use model's id2label if available, else fallback to hardcoded
        self.id2label = self.model.config.id2label if hasattr(self.model.config, 'id2label') else {
            0: "calling", 1: "clapping", 2: "cycling", 3: "dancing", 4: "drinking",
            5: "eating", 6: "fighting", 7: "hugging", 8: "laughing", 9: "listening_to_music",
            10: "running", 11: "sitting", 12: "sleeping", 13: "texting", 14: "using_laptop"
        }
        logger.info(f"HAR module initialized on {self.device} with model {model_name}")

    def predict(self, image_rgb: np.ndarray):
        """
        Args:
            image_rgb: numpy array of shape (H, W, 3) in RGB order (person crop).
        Returns:
            top_action: str
            confidence: float
            all_probs: dict {label: probability}
        """
        # Guard against too-small crops (height or width ≤ 5)
        if image_rgb.shape[0] <= 5 or image_rgb.shape[1] <= 5:
            logger.debug(f"Skipping tiny crop of shape {image_rgb.shape}")
            return "unknown", 0.0, {}

        # Pass numpy array directly with explicit channel format
        inputs = self.processor(
            images=image_rgb,
            return_tensors="pt",
            input_data_format="channels_last"   # tell processor image is (H, W, C)
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()

        top_idx = probs.argmax()
        top_label = self.id2label[top_idx]
        top_conf = float(probs[top_idx])
        all_probs = {self.id2label[i]: float(probs[i]) for i in range(len(probs))}
        return top_label, top_conf, all_probs
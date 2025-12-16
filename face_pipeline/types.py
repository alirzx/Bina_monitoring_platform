from dataclasses import dataclass
from typing import Optional, List

@dataclass
class EmotionResult:
    label: str
    score: float

@dataclass
class FaceResult:
    bbox: List[int]          # [x1, y1, x2, y2]
    confidence: float
    embedding: List[float]
    identity: Optional[str]
    similarity: Optional[float]
    emotion: Optional[EmotionResult] = None
    age: Optional[float] = None

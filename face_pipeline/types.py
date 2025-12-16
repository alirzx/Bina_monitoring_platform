from dataclasses import dataclass
from typing import List, Optional

@dataclass
class EmotionResult:
    label: str
    score: float

@dataclass
class FaceResult:
    bbox: List[int]
    confidence: float
    embedding: List[float]
    identity: Optional[str]
    similarity: Optional[float]
    emotion: Optional[EmotionResult]
    age: Optional[float]

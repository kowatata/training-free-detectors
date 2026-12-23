from dataclasses import asdict, dataclass, field
from typing import Any, Dict

@dataclass
class DetectionResult:
    method: str
    model: str
    score: float
    score_name: str
    higher_is_more_ai: bool
    details: Dict[str, Any] = field(default_factory=dict)
    def to_dict(self) -> dict:
        return asdict(self)

class DetectorError(RuntimeError):
    pass

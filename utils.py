from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

@dataclass
class BoltFrame:
    cx: float
    cy: float
    theta: float
    l_scale: float
    w_scale: float
    total_px: float

@dataclass
class ToolResult:
    name: str
    status: str  # "OK", "FAIL"
    value_mm: Optional[float] = None
    confidence: float = 0.0
    draw_info: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

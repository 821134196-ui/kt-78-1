from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Union, Callable
import numpy as np

Matrix = np.ndarray
Vector = np.ndarray

@dataclass
class Node:
    name: str
    index: int
    is_ground: bool = False

@dataclass
class Stamp:
    rows: List[int]
    cols: List[int]
    values: List[complex]
    rhs_rows: List[int] = field(default_factory=list)
    rhs_values: List[complex] = field(default_factory=list)

@dataclass
class OperatingPoint:
    voltages: Dict[str, float]
    currents: Dict[str, float]
    converged: bool
    iterations: int

@dataclass
class ACResult:
    frequencies: Vector
    voltages: Dict[str, Vector]
    currents: Dict[str, Vector]

@dataclass
class TranResult:
    times: Vector
    voltages: Dict[str, Vector]
    currents: Dict[str, Vector]

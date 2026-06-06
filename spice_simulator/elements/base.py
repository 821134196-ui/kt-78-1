from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np
from ..core.types import Stamp, Node

@dataclass
class Element(ABC):
    name: str
    nodes: List[str]
    params: Dict = field(default_factory=dict)
    extra_index: int = -1

    @abstractmethod
    def get_num_nodes(self) -> int:
        pass

    def needs_extra_row(self) -> bool:
        return False

    def get_extra_rows(self) -> int:
        return 0

    @abstractmethod
    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        pass

    @abstractmethod
    def stamp_ac(self, node_map: Dict[str, int], freq: float, 
                 op_voltages: Dict[str, float]) -> Stamp:
        pass

    @abstractmethod
    def stamp_tran(self, node_map: Dict[str, int], dt: float, method: str,
                   prev_x: np.ndarray, prev_state: Dict) -> Tuple[Stamp, Dict]:
        pass

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        return 0.0

    def init_state(self) -> Dict:
        return {}

@dataclass
class LinearElement(Element):
    pass

@dataclass
class NonlinearElement(Element):
    pass

@dataclass
class DynamicElement(Element):
    pass

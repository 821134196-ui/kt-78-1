from dataclasses import dataclass
from typing import Dict
import numpy as np
from .base import LinearElement
from ..core.types import Stamp

@dataclass
class Resistor(LinearElement):
    def get_num_nodes(self) -> int:
        return 2

    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        n1, n2 = self.nodes
        r = self.params['value']
        g = 1.0 / r if r != 0 else 1e12

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        rows, cols, vals = [], [], []

        if i1 >= 0:
            rows.extend([i1, i1])
            cols.extend([i1, i2])
            vals.extend([g, -g])
        if i2 >= 0:
            rows.extend([i2, i2])
            cols.extend([i1, i2])
            vals.extend([-g, g])

        return Stamp(rows=rows, cols=cols, values=vals)

    def stamp_ac(self, node_map: Dict[str, int], freq: float,
                 op_voltages: Dict[str, float]) -> Stamp:
        return self.stamp_dc(node_map, np.array([]))

    def stamp_tran(self, node_map: Dict[str, int], dt: float, method: str,
                   prev_x: np.ndarray, prev_state: Dict) -> tuple:
        return self.stamp_dc(node_map, prev_x), {}

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        n1, n2 = self.nodes
        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        v1 = x[i1] if i1 >= 0 else 0.0
        v2 = x[i2] if i2 >= 0 else 0.0
        return (v1 - v2) / self.params['value']

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from .base import DynamicElement
from ..core.types import Stamp

@dataclass
class Capacitor(DynamicElement):
    def get_num_nodes(self) -> int:
        return 2

    def init_state(self) -> Dict:
        return {'voltage': 0.0, 'current': 0.0}

    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        return Stamp(rows=[], cols=[], values=[])

    def stamp_ac(self, node_map: Dict[str, int], freq: float,
                 op_voltages: Dict[str, float]) -> Stamp:
        n1, n2 = self.nodes
        c = self.params['value']
        omega = 2 * np.pi * freq
        s = 1j * omega
        g_eq = s * c

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        rows, cols, vals = [], [], []

        if i1 >= 0:
            rows.extend([i1, i1])
            cols.extend([i1, i2])
            vals.extend([g_eq, -g_eq])
        if i2 >= 0:
            rows.extend([i2, i2])
            cols.extend([i1, i2])
            vals.extend([-g_eq, g_eq])

        return Stamp(rows=rows, cols=cols, values=vals)

    def stamp_tran(self, node_map: Dict[str, int], dt: float, method: str,
                   prev_x: np.ndarray, prev_state: Dict) -> Tuple[Stamp, Dict]:
        n1, n2 = self.nodes
        c = self.params['value']

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        v1_prev = prev_x[i1] if i1 >= 0 else 0.0
        v2_prev = prev_x[i2] if i2 >= 0 else 0.0
        v_prev = v1_prev - v2_prev

        i_prev = prev_state.get('current', 0.0)

        if method == 'backward_euler':
            g_eq = c / dt
            i_eq = g_eq * v_prev
        elif method == 'trapezoidal':
            g_eq = 2 * c / dt
            i_eq = g_eq * v_prev + i_prev
        else:
            g_eq = c / dt
            i_eq = g_eq * v_prev

        rows, cols, vals = [], [], []
        rhs_rows, rhs_vals = [], []

        if i1 >= 0:
            rows.extend([i1, i1])
            cols.extend([i1, i2])
            vals.extend([g_eq, -g_eq])
            rhs_rows.append(i1)
            rhs_vals.append(i_eq)
        if i2 >= 0:
            rows.extend([i2, i2])
            cols.extend([i1, i2])
            vals.extend([-g_eq, g_eq])
            rhs_rows.append(i2)
            rhs_vals.append(-i_eq)

        new_state = {'voltage': v_prev, 'current': i_eq}

        return Stamp(rows=rows, cols=cols, values=vals,
                     rhs_rows=rhs_rows, rhs_values=rhs_vals), new_state

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        n1, n2 = self.nodes
        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        v1 = x[i1] if i1 >= 0 else 0.0
        v2 = x[i2] if i2 >= 0 else 0.0
        return self.params['value'] * (v1 - v2)

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from .base import DynamicElement
from ..core.types import Stamp

@dataclass
class Inductor(DynamicElement):
    def get_num_nodes(self) -> int:
        return 2

    def needs_extra_row(self) -> bool:
        return True

    def get_extra_rows(self) -> int:
        return 1

    def init_state(self) -> Dict:
        return {'current': 0.0}

    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        n1, n2 = self.nodes
        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1
        branch_idx = self.extra_index

        rows, cols, vals = [], [], []

        if i1 >= 0:
            rows.append(i1)
            cols.append(branch_idx)
            vals.append(1.0)
        if i2 >= 0:
            rows.append(i2)
            cols.append(branch_idx)
            vals.append(-1.0)

        rows.append(branch_idx)
        if i1 >= 0:
            cols.append(i1)
            vals.append(1.0)
        if i2 >= 0:
            cols.append(i2)
            vals.append(-1.0)

        return Stamp(rows=rows, cols=cols, values=vals)

    def stamp_ac(self, node_map: Dict[str, int], freq: float,
                 op_voltages: Dict[str, float]) -> Stamp:
        n1, n2 = self.nodes
        l = self.params['value']
        omega = 2 * np.pi * freq
        s = 1j * omega
        z_eq = s * l

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1
        branch_idx = self.extra_index

        rows, cols, vals = [], [], []

        if i1 >= 0:
            rows.append(i1)
            cols.append(branch_idx)
            vals.append(1.0)
        if i2 >= 0:
            rows.append(i2)
            cols.append(branch_idx)
            vals.append(-1.0)

        rows.append(branch_idx)
        if i1 >= 0:
            cols.append(i1)
            vals.append(1.0)
        if i2 >= 0:
            cols.append(i2)
            vals.append(-1.0)
        rows.append(branch_idx)
        cols.append(branch_idx)
        vals.append(-z_eq)

        return Stamp(rows=rows, cols=cols, values=vals)

    def stamp_tran(self, node_map: Dict[str, int], dt: float, method: str,
                   prev_x: np.ndarray, prev_state: Dict) -> Tuple[Stamp, Dict]:
        n1, n2 = self.nodes
        l = self.params['value']

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1
        branch_idx = self.extra_index

        i_prev = prev_state.get('current', 0.0)

        if method == 'backward_euler':
            v_eq = i_prev * l / dt
            r_eq = l / dt
        elif method == 'trapezoidal':
            v1_prev = prev_x[i1] if i1 >= 0 else 0.0
            v2_prev = prev_x[i2] if i2 >= 0 else 0.0
            v_prev = v1_prev - v2_prev
            v_eq = v_prev + i_prev * l / dt
            r_eq = l / dt
        else:
            v_eq = i_prev * l / dt
            r_eq = l / dt

        rows, cols, vals = [], [], []
        rhs_rows, rhs_vals = [], []

        if i1 >= 0:
            rows.append(i1)
            cols.append(branch_idx)
            vals.append(1.0)
        if i2 >= 0:
            rows.append(i2)
            cols.append(branch_idx)
            vals.append(-1.0)

        rows.append(branch_idx)
        if i1 >= 0:
            cols.append(i1)
            vals.append(1.0)
        if i2 >= 0:
            cols.append(i2)
            vals.append(-1.0)
        rows.append(branch_idx)
        cols.append(branch_idx)
        vals.append(-r_eq)
        rhs_rows.append(branch_idx)
        rhs_vals.append(-v_eq)

        new_state = {'current': i_prev}

        return Stamp(rows=rows, cols=cols, values=vals,
                     rhs_rows=rhs_rows, rhs_values=rhs_vals), new_state

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        return x[self.extra_index]

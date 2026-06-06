from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from .base import NonlinearElement
from ..core.types import Stamp

@dataclass
class Diode(NonlinearElement):
    def get_num_nodes(self) -> int:
        return 2

    def _get_params(self) -> Dict:
        return {
            'Is': self.params.get('Is', 1e-14),
            'n': self.params.get('n', 1.0),
            'Vt': self.params.get('Vt', 25.85e-3),
            'Rs': self.params.get('Rs', 0.0),
            'Cjo': self.params.get('Cjo', 0.0),
            'Vj': self.params.get('Vj', 0.7),
            'm': self.params.get('m', 0.5),
        }

    def _diode_current(self, vd: float) -> Tuple[float, float]:
        params = self._get_params()
        Is, n, Vt = params['Is'], params['n'], params['Vt']

        vd_clamped = max(min(vd, 0.8), -100.0)

        if vd_clamped > -5 * n * Vt:
            exp_term = np.exp(vd_clamped / (n * Vt))
            I = Is * (exp_term - 1.0)
            g = Is * exp_term / (n * Vt)
        else:
            I = -Is
            g = 0.0

        return I, g

    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        n1, n2 = self.nodes
        params = self._get_params()

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        v1 = x[i1] if i1 >= 0 else 0.0
        v2 = x[i2] if i2 >= 0 else 0.0
        vd = v1 - v2

        I_eq, g_eq = self._diode_current(vd)
        I_eq = I_eq - g_eq * vd

        rows, cols, vals = [], [], []
        rhs_rows, rhs_vals = [], []

        if params['Rs'] > 0:
            g_rs = 1.0 / params['Rs']
            if i1 >= 0:
                rows.extend([i1, i1])
                cols.extend([i1, i2])
                vals.extend([g_rs, -g_rs])
            if i2 >= 0:
                rows.extend([i2, i2])
                cols.extend([i1, i2])
                vals.extend([-g_rs, g_rs])
        else:
            if i1 >= 0:
                rows.extend([i1, i1])
                cols.extend([i1, i2])
                vals.extend([g_eq, -g_eq])
                rhs_rows.append(i1)
                rhs_vals.append(-I_eq)
            if i2 >= 0:
                rows.extend([i2, i2])
                cols.extend([i1, i2])
                vals.extend([-g_eq, g_eq])
                rhs_rows.append(i2)
                rhs_vals.append(I_eq)

        return Stamp(rows=rows, cols=cols, values=vals,
                     rhs_rows=rhs_rows, rhs_values=rhs_vals)

    def stamp_ac(self, node_map: Dict[str, int], freq: float,
                 op_voltages: Dict[str, float]) -> Stamp:
        n1, n2 = self.nodes
        params = self._get_params()

        v1 = op_voltages.get(n1, 0.0)
        v2 = op_voltages.get(n2, 0.0)
        vd = v1 - v2

        _, g_eq = self._diode_current(vd)

        omega = 2 * np.pi * freq
        if params['Cjo'] > 0 and vd < params['Vj']:
            cj = params['Cjo'] / (1.0 - vd / params['Vj']) ** params['m']
            g_eq += 1j * omega * cj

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
        params = self._get_params()

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        v1_prev = prev_x[i1] if i1 >= 0 else 0.0
        v2_prev = prev_x[i2] if i2 >= 0 else 0.0
        vd_prev = v1_prev - v2_prev

        I_eq, g_eq = self._diode_current(vd_prev)
        I_eq = I_eq - g_eq * vd_prev

        rows, cols, vals = [], [], []
        rhs_rows, rhs_vals = [], []

        if i1 >= 0:
            rows.extend([i1, i1])
            cols.extend([i1, i2])
            vals.extend([g_eq, -g_eq])
            rhs_rows.append(i1)
            rhs_vals.append(-I_eq)
        if i2 >= 0:
            rows.extend([i2, i2])
            cols.extend([i1, i2])
            vals.extend([-g_eq, g_eq])
            rhs_rows.append(i2)
            rhs_vals.append(I_eq)

        if params['Cjo'] > 0 and vd_prev < params['Vj']:
            cj = params['Cjo'] / (1.0 - vd_prev / params['Vj']) ** params['m']
            if method == 'backward_euler':
                g_cap = cj / dt
                i_cap = g_cap * vd_prev
            else:
                g_cap = 2 * cj / dt
                i_cap = g_cap * vd_prev + prev_state.get('cap_current', 0.0)

            if i1 >= 0:
                rows.extend([i1, i1])
                cols.extend([i1, i2])
                vals.extend([g_cap, -g_cap])
                rhs_rows.append(i1)
                rhs_vals.append(i_cap)
            if i2 >= 0:
                rows.extend([i2, i2])
                cols.extend([i1, i2])
                vals.extend([-g_cap, g_cap])
                rhs_rows.append(i2)
                rhs_vals.append(-i_cap)
        else:
            i_cap = 0.0

        new_state = {'cap_current': i_cap}

        return Stamp(rows=rows, cols=cols, values=vals,
                     rhs_rows=rhs_rows, rhs_values=rhs_vals), new_state

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        n1, n2 = self.nodes
        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        v1 = x[i1] if i1 >= 0 else 0.0
        v2 = x[i2] if i2 >= 0 else 0.0
        vd = v1 - v2

        I, _ = self._diode_current(vd)
        return I

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from .base import LinearElement
from ..core.types import Stamp

@dataclass
class VSource(LinearElement):
    def get_num_nodes(self) -> int:
        return 2

    def needs_extra_row(self) -> bool:
        return True

    def get_extra_rows(self) -> int:
        return 1

    def _get_value(self, t: float = 0.0) -> float:
        src_type = self.params.get('type', 'dc')
        if src_type == 'dc':
            return self.params['value']
        elif src_type == 'sin':
            vo = self.params.get('vo', 0.0)
            va = self.params.get('va', 1.0)
            freq = self.params.get('freq', 1.0)
            phase = self.params.get('phase', 0.0)
            return vo + va * np.sin(2 * np.pi * freq * t + np.radians(phase))
        elif src_type == 'pulse':
            v1 = self.params.get('v1', 0.0)
            v2 = self.params.get('v2', 1.0)
            td = self.params.get('td', 0.0)
            tr = self.params.get('tr', 1e-9)
            tf = self.params.get('tf', 1e-9)
            pw = self.params.get('pw', 1e-6)
            period = self.params.get('period', 1e-3)
            if t < td:
                return v1
            t_mod = (t - td) % period
            if t_mod < tr:
                return v1 + (v2 - v1) * t_mod / tr
            elif t_mod < tr + pw:
                return v2
            elif t_mod < tr + pw + tf:
                return v2 - (v2 - v1) * (t_mod - tr - pw) / tf
            else:
                return v1
        else:
            return self.params.get('value', 0.0)

    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        n1, n2 = self.nodes
        value = self._get_value(0.0)

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1
        branch_idx = self.extra_index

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
        rhs_rows.append(branch_idx)
        rhs_vals.append(value)

        return Stamp(rows=rows, cols=cols, values=vals,
                     rhs_rows=rhs_rows, rhs_values=rhs_vals)

    def stamp_ac(self, node_map: Dict[str, int], freq: float,
                 op_voltages: Dict[str, float]) -> Stamp:
        n1, n2 = self.nodes
        ac_mag = self.params.get('ac_mag', 0.0)

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1
        branch_idx = self.extra_index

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
        rhs_rows.append(branch_idx)
        rhs_vals.append(ac_mag)

        return Stamp(rows=rows, cols=cols, values=vals,
                     rhs_rows=rhs_rows, rhs_values=rhs_vals)

    def stamp_tran(self, node_map: Dict[str, int], dt: float, method: str,
                   prev_x: np.ndarray, prev_state: Dict) -> Tuple[Stamp, Dict]:
        n1, n2 = self.nodes
        t = prev_state.get('time', 0.0)
        value = self._get_value(t)

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1
        branch_idx = self.extra_index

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
        rhs_rows.append(branch_idx)
        rhs_vals.append(value)

        new_state = {'time': t + dt}

        return Stamp(rows=rows, cols=cols, values=vals,
                     rhs_rows=rhs_rows, rhs_values=rhs_vals), new_state

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        return x[self.extra_index]


@dataclass
class ISource(LinearElement):
    def get_num_nodes(self) -> int:
        return 2

    def _get_value(self, t: float = 0.0) -> float:
        src_type = self.params.get('type', 'dc')
        if src_type == 'dc':
            return self.params['value']
        elif src_type == 'sin':
            io = self.params.get('io', 0.0)
            ia = self.params.get('ia', 1.0)
            freq = self.params.get('freq', 1.0)
            phase = self.params.get('phase', 0.0)
            return io + ia * np.sin(2 * np.pi * freq * t + np.radians(phase))
        else:
            return self.params.get('value', 0.0)

    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        n1, n2 = self.nodes
        value = self._get_value(0.0)

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        rhs_rows, rhs_vals = [], []

        if i1 >= 0:
            rhs_rows.append(i1)
            rhs_vals.append(-value)
        if i2 >= 0:
            rhs_rows.append(i2)
            rhs_vals.append(value)

        return Stamp(rows=[], cols=[], values=[],
                     rhs_rows=rhs_rows, rhs_values=rhs_vals)

    def stamp_ac(self, node_map: Dict[str, int], freq: float,
                 op_voltages: Dict[str, float]) -> Stamp:
        n1, n2 = self.nodes
        ac_mag = self.params.get('ac_mag', 0.0)

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        rhs_rows, rhs_vals = [], []

        if i1 >= 0:
            rhs_rows.append(i1)
            rhs_vals.append(-ac_mag)
        if i2 >= 0:
            rhs_rows.append(i2)
            rhs_vals.append(ac_mag)

        return Stamp(rows=[], cols=[], values=[],
                     rhs_rows=rhs_rows, rhs_values=rhs_vals)

    def stamp_tran(self, node_map: Dict[str, int], dt: float, method: str,
                   prev_x: np.ndarray, prev_state: Dict) -> Tuple[Stamp, Dict]:
        n1, n2 = self.nodes
        t = prev_state.get('time', 0.0)
        value = self._get_value(t)

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1

        rhs_rows, rhs_vals = [], []

        if i1 >= 0:
            rhs_rows.append(i1)
            rhs_vals.append(-value)
        if i2 >= 0:
            rhs_rows.append(i2)
            rhs_vals.append(value)

        new_state = {'time': t + dt}

        return Stamp(rows=[], cols=[], values=[],
                     rhs_rows=rhs_rows, rhs_values=rhs_vals), new_state

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        return self._get_value()


@dataclass
class VCCS(LinearElement):
    def get_num_nodes(self) -> int:
        return 4

    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        n1, n2, n3, n4 = self.nodes
        gm = self.params['value']

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1
        i3 = node_map[n3] if n3 in node_map else -1
        i4 = node_map[n4] if n4 in node_map else -1

        rows, cols, vals = [], [], []

        if i1 >= 0:
            if i3 >= 0:
                rows.append(i1)
                cols.append(i3)
                vals.append(gm)
            if i4 >= 0:
                rows.append(i1)
                cols.append(i4)
                vals.append(-gm)
        if i2 >= 0:
            if i3 >= 0:
                rows.append(i2)
                cols.append(i3)
                vals.append(-gm)
            if i4 >= 0:
                rows.append(i2)
                cols.append(i4)
                vals.append(gm)

        return Stamp(rows=rows, cols=cols, values=vals)

    def stamp_ac(self, node_map: Dict[str, int], freq: float,
                 op_voltages: Dict[str, float]) -> Stamp:
        return self.stamp_dc(node_map, np.array([]))

    def stamp_tran(self, node_map: Dict[str, int], dt: float, method: str,
                   prev_x: np.ndarray, prev_state: Dict) -> Tuple[Stamp, Dict]:
        return self.stamp_dc(node_map, prev_x), {}

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        n1, n2, n3, n4 = self.nodes
        i3 = node_map[n3] if n3 in node_map else -1
        i4 = node_map[n4] if n4 in node_map else -1

        v3 = x[i3] if i3 >= 0 else 0.0
        v4 = x[i4] if i4 >= 0 else 0.0
        return self.params['value'] * (v3 - v4)


@dataclass
class VCVS(LinearElement):
    def get_num_nodes(self) -> int:
        return 4

    def needs_extra_row(self) -> bool:
        return True

    def get_extra_rows(self) -> int:
        return 1

    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        n1, n2, n3, n4 = self.nodes
        gain = self.params['value']

        i1 = node_map[n1] if n1 in node_map else -1
        i2 = node_map[n2] if n2 in node_map else -1
        i3 = node_map[n3] if n3 in node_map else -1
        i4 = node_map[n4] if n4 in node_map else -1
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
        if i3 >= 0:
            rows.append(branch_idx)
            cols.append(i3)
            vals.append(-gain)
        if i4 >= 0:
            rows.append(branch_idx)
            cols.append(i4)
            vals.append(gain)

        return Stamp(rows=rows, cols=cols, values=vals)

    def stamp_ac(self, node_map: Dict[str, int], freq: float,
                 op_voltages: Dict[str, float]) -> Stamp:
        return self.stamp_dc(node_map, np.array([]))

    def stamp_tran(self, node_map: Dict[str, int], dt: float, method: str,
                   prev_x: np.ndarray, prev_state: Dict) -> Tuple[Stamp, Dict]:
        return self.stamp_dc(node_map, prev_x), {}

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        return x[self.extra_index]


@dataclass
class CCCS(LinearElement):
    def get_num_nodes(self) -> int:
        return 2

    def needs_extra_row(self) -> bool:
        return True

    def get_extra_rows(self) -> int:
        return 1

    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        n1, n2 = self.nodes
        gain = self.params['value']
        ctrl_vsource = self.params['ctrl_vsource']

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
        cols.append(branch_idx)
        vals.append(1.0)
        cols.append(gain)
        vals.append(-gain)

        return Stamp(rows=rows, cols=cols, values=vals)

    def stamp_ac(self, node_map: Dict[str, int], freq: float,
                 op_voltages: Dict[str, float]) -> Stamp:
        return self.stamp_dc(node_map, np.array([]))

    def stamp_tran(self, node_map: Dict[str, int], dt: float, method: str,
                   prev_x: np.ndarray, prev_state: Dict) -> Tuple[Stamp, Dict]:
        return self.stamp_dc(node_map, prev_x), {}

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        return x[self.extra_index]


@dataclass
class CCVS(LinearElement):
    def get_num_nodes(self) -> int:
        return 2

    def needs_extra_row(self) -> bool:
        return True

    def get_extra_rows(self) -> int:
        return 1

    def stamp_dc(self, node_map: Dict[str, int], x: np.ndarray) -> Stamp:
        n1, n2 = self.nodes
        gain = self.params['value']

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
        cols.append(branch_idx)
        vals.append(-gain)

        return Stamp(rows=rows, cols=cols, values=vals)

    def stamp_ac(self, node_map: Dict[str, int], freq: float,
                 op_voltages: Dict[str, float]) -> Stamp:
        return self.stamp_dc(node_map, np.array([]))

    def stamp_tran(self, node_map: Dict[str, int], dt: float, method: str,
                   prev_x: np.ndarray, prev_state: Dict) -> Tuple[Stamp, Dict]:
        return self.stamp_dc(node_map, prev_x), {}

    def get_current(self, x: np.ndarray, node_map: Dict[str, int]) -> float:
        return x[self.extra_index]

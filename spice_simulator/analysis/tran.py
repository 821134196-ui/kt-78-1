import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from ..circuit import Circuit
from ..solvers import newton_raphson
from ..core.types import TranResult

@dataclass
class TranSweepResult:
    times: np.ndarray
    voltages: Dict[str, np.ndarray]
    currents: Dict[str, np.ndarray]

class TranAnalysis:
    def __init__(self, circuit: Circuit):
        self.circuit = circuit
        self.element_states: Dict[str, Dict] = {}

    def reset(self) -> None:
        self.element_states = self.circuit.init_element_states()

    def run(self, t_start: float, t_end: float,
            dt: Optional[float] = None,
            method: str = 'trapezoidal',
            adaptive: bool = True,
            tol: float = 1e-6,
            max_iter: int = 50) -> TranSweepResult:
        self.reset()

        if dt is None:
            dt = (t_end - t_start) / 1000

        times = []
        voltages_list = {name: [] for name in self.circuit.nodes}
        if self.circuit.ground_node:
            voltages_list[self.circuit.ground_node] = []
        currents_list = {elem.name: [] for elem in self.circuit.elements}

        t = t_start
        x_prev = np.zeros(self.circuit.matrix_size)

        times.append(t)
        self._record_state(x_prev, voltages_list, currents_list)

        while t < t_end:
            if t + dt > t_end:
                dt = t_end - t

            x_new = self._step(t, dt, x_prev, method, tol, max_iter)

            if adaptive and self._needs_smaller_step(x_prev, x_new, dt):
                dt = dt / 2
                continue

            t += dt
            x_prev = x_new

            times.append(t)
            self._record_state(x_new, voltages_list, currents_list)

            if adaptive:
                dt = self._adjust_step_size(dt, x_prev, x_new)

        voltages = {k: np.array(v) for k, v in voltages_list.items()}
        currents = {k: np.array(v) for k, v in currents_list.items()}

        return TranSweepResult(
            times=np.array(times),
            voltages=voltages,
            currents=currents
        )

    def _step(self, t: float, dt: float, x_prev: np.ndarray,
              method: str, tol: float, max_iter: int) -> np.ndarray:
        def tran_residual(x):
            matrix, rhs, new_states = self.circuit.assemble_matrix_tran(
                dt, method, x_prev, self.element_states
            )
            residual = matrix @ x - rhs
            self.element_states = new_states
            return matrix, -residual

        x, converged, _ = newton_raphson(
            tran_residual, x_prev, tol, max_iter
        )

        if not converged:
            print(f"警告: 在 t={t:.3e} 处未收敛")

        return x

    def _needs_smaller_step(self, x_old: np.ndarray, x_new: np.ndarray,
                            dt: float, threshold: float = 0.5) -> bool:
        rel_change = np.max(np.abs(x_new - x_old)) / (np.max(np.abs(x_new)) + 1e-12)
        return rel_change > threshold

    def _adjust_step_size(self, dt: float, x_old: np.ndarray,
                          x_new: np.ndarray) -> float:
        rel_change = np.max(np.abs(x_new - x_old)) / (np.max(np.abs(x_new)) + 1e-12)

        if rel_change < 0.01:
            return min(dt * 2, dt * 10)
        elif rel_change > 0.1:
            return max(dt / 2, dt / 10)
        else:
            return dt

    def _record_state(self, x: np.ndarray,
                      voltages_list: Dict[str, list],
                      currents_list: Dict[str, list]) -> None:
        node_voltages = self.circuit.get_node_voltages(x)
        elem_currents = self.circuit.get_element_currents(x)

        for name, v in node_voltages.items():
            voltages_list[name].append(v)

        for name, i in elem_currents.items():
            currents_list[name].append(i)

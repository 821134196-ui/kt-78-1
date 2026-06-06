import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
from ..circuit import Circuit
from ..solvers import newton_raphson
from ..core.types import OperatingPoint

@dataclass
class DCSweepResult:
    sweep_values: np.ndarray
    voltages: Dict[str, np.ndarray]
    currents: Dict[str, np.ndarray]

class DCAnalysis:
    def __init__(self, circuit: Circuit):
        self.circuit = circuit

    def operating_point(self, tol: float = 1e-6, max_iter: int = 100) -> OperatingPoint:
        x0 = np.zeros(self.circuit.matrix_size)

        if self.circuit.has_nonlinear_elements():
            x, converged, iters = newton_raphson(
                self._dc_residual, x0, tol, max_iter
            )
        else:
            matrix, rhs = self.circuit.assemble_matrix_dc(x0)
            x = np.linalg.solve(matrix, rhs)
            converged = True
            iters = 1

        voltages = self.circuit.get_node_voltages(x)
        currents = self.circuit.get_element_currents(x)

        return OperatingPoint(
            voltages=voltages,
            currents=currents,
            converged=converged,
            iterations=iters
        )

    def sweep(self, source_name: str, start: float, end: float,
              num_steps: int = 100, tol: float = 1e-6,
              max_iter: int = 100) -> DCSweepResult:
        sweep_values = np.linspace(start, end, num_steps)

        voltages_list = {name: [] for name in self.circuit.nodes}
        if self.circuit.ground_node:
            voltages_list[self.circuit.ground_node] = []

        currents_list = {elem.name: [] for elem in self.circuit.elements}

        x_prev = np.zeros(self.circuit.matrix_size)

        for val in sweep_values:
            self._set_source_value(source_name, val)

            x, converged, _ = newton_raphson(
                self._dc_residual, x_prev, tol, max_iter
            )

            node_voltages = self.circuit.get_node_voltages(x)
            elem_currents = self.circuit.get_element_currents(x)

            for name, v in node_voltages.items():
                voltages_list[name].append(v)

            for name, i in elem_currents.items():
                currents_list[name].append(i)

            x_prev = x

        voltages = {k: np.array(v) for k, v in voltages_list.items()}
        currents = {k: np.array(v) for k, v in currents_list.items()}

        return DCSweepResult(
            sweep_values=sweep_values,
            voltages=voltages,
            currents=currents
        )

    def _dc_residual(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        matrix, rhs = self.circuit.assemble_matrix_dc(x)
        residual = matrix @ x - rhs
        return matrix, -residual

    def _set_source_value(self, source_name: str, value: float) -> None:
        for elem in self.circuit.elements:
            if elem.name == source_name:
                elem.params['value'] = value
                break

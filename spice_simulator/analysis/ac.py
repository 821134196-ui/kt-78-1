import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass
from ..circuit import Circuit
from ..core.types import ACResult
from .dc import DCAnalysis

@dataclass
class ACSweepResult:
    frequencies: np.ndarray
    voltages: Dict[str, np.ndarray]
    currents: Dict[str, np.ndarray]

class ACAnalysis:
    def __init__(self, circuit: Circuit):
        self.circuit = circuit
        self.op_voltages: Optional[Dict[str, float]] = None

    def compute_operating_point(self) -> Dict[str, float]:
        dc_analysis = DCAnalysis(self.circuit)
        op = dc_analysis.operating_point()
        self.op_voltages = op.voltages
        return self.op_voltages

    def sweep(self, f_start: float, f_end: float,
              num_points: int = 100,
              scale: str = 'log',
              use_op_voltages: bool = True) -> ACSweepResult:
        if use_op_voltages and self.op_voltages is None:
            self.compute_operating_point()

        op = self.op_voltages if use_op_voltages else {n: 0.0 for n in self.circuit.nodes}
        if self.circuit.ground_node:
            op[self.circuit.ground_node] = 0.0

        if scale == 'log':
            frequencies = np.logspace(np.log10(f_start), np.log10(f_end), num_points)
        else:
            frequencies = np.linspace(f_start, f_end, num_points)

        voltages = {name: np.zeros(num_points, dtype=complex) for name in self.circuit.nodes}
        if self.circuit.ground_node:
            voltages[self.circuit.ground_node] = np.zeros(num_points, dtype=complex)

        currents = {elem.name: np.zeros(num_points, dtype=complex)
                    for elem in self.circuit.elements}

        for i, freq in enumerate(frequencies):
            matrix, rhs = self.circuit.assemble_matrix_ac(freq, op)
            try:
                x = np.linalg.solve(matrix, rhs)
            except np.linalg.LinAlgError:
                x = np.zeros(self.circuit.matrix_size, dtype=complex)

            for name, idx in self.circuit.nodes.items():
                voltages[name][i] = x[idx]

            for elem in self.circuit.elements:
                try:
                    currents[elem.name][i] = elem.get_current(x, self.circuit.nodes)
                except:
                    pass

        return ACSweepResult(
            frequencies=frequencies,
            voltages=voltages,
            currents=currents
        )

    def get_gain_phase(self, result: ACSweepResult,
                       output_node: str,
                       input_node: Optional[str] = None) -> tuple:
        if input_node:
            v_out = result.voltages[output_node]
            v_in = result.voltages.get(input_node, 1.0)
            gain = v_out / v_in
        else:
            gain = result.voltages[output_node]

        mag_db = 20 * np.log10(np.abs(gain) + 1e-12)
        phase = np.angle(gain, deg=True)

        return mag_db, phase

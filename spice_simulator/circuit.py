from typing import List, Dict, Optional, Tuple
import numpy as np
from .parser import NetlistParser
from .elements import Element, NonlinearElement, DynamicElement
from .core.types import Stamp

class Circuit:
    def __init__(self):
        self.elements: List[Element] = []
        self.nodes: Dict[str, int] = {}
        self.ground_node: Optional[str] = None
        self.num_extra_rows: int = 0
        self.matrix_size: int = 0

    def add_element(self, element: Element) -> 'Circuit':
        self.elements.append(element)
        return self

    def build_from_netlist(self, netlist: str) -> 'Circuit':
        parser = NetlistParser()
        parser.parse(netlist)
        self.elements = parser.elements
        self._build_node_map()
        return self

    def build_from_file(self, filepath: str) -> 'Circuit':
        parser = NetlistParser()
        parser.parse_file(filepath)
        self.elements = parser.elements
        self._build_node_map()
        return self

    def _build_node_map(self) -> None:
        all_nodes = set()
        for elem in self.elements:
            all_nodes.update(elem.nodes)

        ground_nodes = [n for n in all_nodes if n in ['0', 'GND', 'gnd']]
        if ground_nodes:
            self.ground_node = ground_nodes[0]
            all_nodes.discard(self.ground_node)

        node_list = sorted(all_nodes)
        self.nodes = {name: idx for idx, name in enumerate(node_list)}

        extra_row_idx = len(self.nodes)
        for elem in self.elements:
            if elem.needs_extra_row():
                elem.extra_index = extra_row_idx
                extra_row_idx += elem.get_extra_rows()

        self.num_extra_rows = extra_row_idx - len(self.nodes)
        self.matrix_size = len(self.nodes) + self.num_extra_rows

    def get_node_index(self, node_name: str) -> int:
        if node_name == self.ground_node:
            return -1
        return self.nodes.get(node_name, -1)

    def get_node_name(self, index: int) -> Optional[str]:
        for name, idx in self.nodes.items():
            if idx == index:
                return name
        return None

    def assemble_matrix_dc(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        matrix = np.zeros((self.matrix_size, self.matrix_size), dtype=float)
        rhs = np.zeros(self.matrix_size, dtype=float)

        for elem in self.elements:
            stamp = elem.stamp_dc(self.nodes, x)
            self._apply_stamp(matrix, rhs, stamp)

        return matrix, rhs

    def assemble_matrix_ac(self, freq: float, op_voltages: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        matrix = np.zeros((self.matrix_size, self.matrix_size), dtype=complex)
        rhs = np.zeros(self.matrix_size, dtype=complex)

        for elem in self.elements:
            stamp = elem.stamp_ac(self.nodes, freq, op_voltages)
            self._apply_stamp(matrix, rhs, stamp)

        return matrix, rhs

    def assemble_matrix_tran(self, dt: float, method: str,
                             prev_x: np.ndarray,
                             element_states: Dict[str, Dict]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict]]:
        matrix = np.zeros((self.matrix_size, self.matrix_size), dtype=float)
        rhs = np.zeros(self.matrix_size, dtype=float)
        new_states = {}

        for elem in self.elements:
            prev_state = element_states.get(elem.name, elem.init_state())
            stamp, new_state = elem.stamp_tran(self.nodes, dt, method, prev_x, prev_state)
            self._apply_stamp(matrix, rhs, stamp)
            new_states[elem.name] = new_state

        return matrix, rhs, new_states

    def _apply_stamp(self, matrix: np.ndarray, rhs: np.ndarray, stamp: Stamp) -> None:
        for r, c, v in zip(stamp.rows, stamp.cols, stamp.values):
            if 0 <= r < matrix.shape[0] and 0 <= c < matrix.shape[1]:
                matrix[r, c] += v

        for r, v in zip(stamp.rhs_rows, stamp.rhs_values):
            if 0 <= r < rhs.shape[0]:
                rhs[r] += v

    def has_nonlinear_elements(self) -> bool:
        return any(isinstance(e, NonlinearElement) for e in self.elements)

    def has_dynamic_elements(self) -> bool:
        return any(isinstance(e, DynamicElement) for e in self.elements)

    def get_element_currents(self, x: np.ndarray) -> Dict[str, float]:
        currents = {}
        for elem in self.elements:
            try:
                currents[elem.name] = elem.get_current(x, self.nodes)
            except:
                pass
        return currents

    def get_node_voltages(self, x: np.ndarray) -> Dict[str, float]:
        voltages = {self.ground_node: 0.0} if self.ground_node else {}
        for name, idx in self.nodes.items():
            voltages[name] = x[idx]
        return voltages

    def init_element_states(self) -> Dict[str, Dict]:
        states = {}
        for elem in self.elements:
            states[elem.name] = elem.init_state()
        return states

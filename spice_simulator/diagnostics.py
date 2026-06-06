import numpy as np
from typing import List, Dict, Tuple, Optional
from .circuit import Circuit
from .core.matrix import SingularMatrixError

class CircuitDiagnostics:
    def __init__(self, circuit: Circuit):
        self.circuit = circuit
        self.warnings: List[str] = []
        self.errors: List[str] = []

    def check_all(self) -> Tuple[List[str], List[str]]:
        self.warnings = []
        self.errors = []

        self.check_ground_node()
        self.check_floating_nodes()
        self.check_voltage_loops()
        self.check_current_cuts()
        self.check_matrix_singularity()

        return self.warnings, self.errors

    def check_ground_node(self) -> bool:
        if self.circuit.ground_node is None:
            self.errors.append("错误: 电路中没有接地节点（节点0或GND）")
            return False
        return True

    def check_floating_nodes(self) -> List[str]:
        floating_nodes = []

        for node_name in self.circuit.nodes:
            connected_elements = [
                elem for elem in self.circuit.elements
                if node_name in elem.nodes
            ]

            if len(connected_elements) < 2:
                dc_connected = False
                for elem in connected_elements:
                    elem_type = type(elem).__name__
                    if elem_type in ['Resistor', 'VSource', 'ISource', 'Diode']:
                        dc_connected = True
                        break

                if not dc_connected:
                    floating_nodes.append(node_name)
                    self.warnings.append(f"警告: 节点 {node_name} 可能是浮空节点")

        return floating_nodes

    def check_voltage_loops(self) -> List[List[str]]:
        voltage_sources = [
            elem for elem in self.circuit.elements
            if elem.name.startswith('V')
        ]

        loops = []
        if len(voltage_sources) >= 2:
            for i, vs1 in enumerate(voltage_sources):
                for vs2 in voltage_sources[i + 1:]:
                    common_nodes = set(vs1.nodes) & set(vs2.nodes)
                    if len(common_nodes) >= 2:
                        loops.append([vs1.name, vs2.name])
                        self.errors.append(
                            f"错误: 电压源 {vs1.name} 和 {vs2.name} 形成了电压环"
                        )

        return loops

    def check_current_cuts(self) -> List[List[str]]:
        current_sources = [
            elem for elem in self.circuit.elements
            if elem.name.startswith('I')
        ]

        cuts = []
        for isrc in current_sources:
            n1, n2 = isrc.nodes
            connected_to_ground = (
                n1 == self.circuit.ground_node or
                n2 == self.circuit.ground_node
            )
            if not connected_to_ground:
                n1_connections = [
                    e for e in self.circuit.elements
                    if n1 in e.nodes and e != isrc
                ]
                has_parallel_path = any(
                    e.name.startswith(('R', 'V', 'C'))
                    for e in n1_connections
                )
                if not has_parallel_path:
                    cuts.append([isrc.name])
                    self.warnings.append(
                        f"警告: 电流源 {isrc.name} 可能没有并联导电路径"
                    )

        return cuts

    def check_matrix_singularity(self) -> Tuple[bool, float]:
        x0 = np.zeros(self.circuit.matrix_size)
        try:
            matrix, _ = self.circuit.assemble_matrix_dc(x0)
            cond = np.linalg.cond(matrix) if matrix.size > 0 else float('inf')

            if cond > 1e10:
                self.errors.append(
                    f"错误: MNA矩阵病态或奇异，条件数 = {cond:.2e}"
                )
                self._diagnose_singularity(matrix)
                return True, cond

            return False, cond

        except Exception as e:
            self.errors.append(f"错误: 矩阵构建失败: {e}")
            return True, float('inf')

    def _diagnose_singularity(self, matrix: np.ndarray) -> None:
        if matrix.shape[0] == 0:
            return

        zero_rows = np.where(~matrix.any(axis=1))[0]
        zero_cols = np.where(~matrix.any(axis=0))[0]

        for row in zero_rows:
            if row < len(self.circuit.nodes):
                node_name = self.circuit.get_node_name(row)
                self.errors.append(f"  - 节点 {node_name} 对应的行全为0")

        for col in zero_cols:
            if col < len(self.circuit.nodes):
                node_name = self.circuit.get_node_name(col)
                self.errors.append(f"  - 节点 {node_name} 对应的列全为0")

    def get_diagnostic_report(self) -> str:
        warnings, errors = self.check_all()

        report = ["=" * 60]
        report.append("电路诊断报告")
        report.append("=" * 60)

        report.append(f"\n节点数量: {len(self.circuit.nodes)}")
        report.append(f"元件数量: {len(self.circuit.elements)}")
        report.append(f"接地节点: {self.circuit.ground_node}")

        if errors:
            report.append("\n[错误]")
            for err in errors:
                report.append(f"  {err}")

        if warnings:
            report.append("\n[警告]")
            for warn in warnings:
                report.append(f"  {warn}")

        if not errors and not warnings:
            report.append("\n✓ 未检测到问题，电路配置看起来正确")

        report.append("\n" + "=" * 60)

        return "\n".join(report)

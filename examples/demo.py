import sys
sys.path.insert(0, '..')

from spice_simulator import Circuit, DCAnalysis, ACAnalysis, TranAnalysis
from spice_simulator.diagnostics import CircuitDiagnostics
from spice_simulator.visualization import (
    plot_dc_sweep, plot_ac_bode, plot_tran, save_figure, export_to_csv
)

def demo_voltage_divider():
    print("=" * 60)
    print("示例1: 分压电路 - 直流工作点分析")
    print("=" * 60)

    netlist = """
* 分压电路
V1 1 0 DC 5V
R1 1 2 1k
R2 2 0 1k
.end
"""

    circuit = Circuit()
    circuit.build_from_netlist(netlist)

    diag = CircuitDiagnostics(circuit)
    print(diag.get_diagnostic_report())

    dc = DCAnalysis(circuit)
    op = dc.operating_point()

    print(f"\n工作点分析结果:")
    print(f"  收敛: {'是' if op.converged else '否'} (迭代次数: {op.iterations})")
    print(f"  节点电压:")
    for node, voltage in op.voltages.items():
        print(f"    V({node}) = {voltage:.4f} V")
    print(f"  元件电流:")
    for elem, current in op.currents.items():
        print(f"    I({elem}) = {current*1000:.4f} mA")

def demo_rc_filter_ac():
    print("\n" + "=" * 60)
    print("示例2: RC低通滤波器 - AC分析（伯德图）")
    print("=" * 60)

    netlist = """
* RC低通滤波器
V1 1 0 DC 5V AC 1V
R1 1 2 1k
C1 2 0 1u
.end
"""

    circuit = Circuit()
    circuit.build_from_netlist(netlist)

    ac = ACAnalysis(circuit)
    result = ac.sweep(1, 100e3, 100, scale='log')

    print(f"AC分析完成: {len(result.frequencies)} 个频率点")
    print(f"截止频率约: {1/(2 * 3.1416 * 1e3 * 1e-6):.1f} Hz")

    mag_db, phase = ac.get_gain_phase(result, '2', '1')
    fc_idx = (mag_db > -3).sum() - 1
    if fc_idx >= 0:
        print(f"仿真截止频率: {result.frequencies[fc_idx]:.1f} Hz")

    fig = plot_ac_bode(result, '2', '1', title="RC Low-Pass Filter Bode Plot")
    save_figure(fig, 'rc_filter_bode.png')
    print("已保存: rc_filter_bode.png")

def demo_diode_rectifier():
    print("\n" + "=" * 60)
    print("示例3: 二极管整流电路 - 瞬态分析")
    print("=" * 60)

    netlist = """
* 二极管半波整流电路
V1 1 0 SIN(0 5 60)
D1 1 2
R1 2 0 1k
C1 2 0 10u
.end
"""

    circuit = Circuit()
    circuit.build_from_netlist(netlist)

    tran = TranAnalysis(circuit)
    result = tran.run(0, 50e-3, 100e-6, method='trapezoidal')

    print(f"瞬态分析完成: {len(result.times)} 个时间点")
    print(f"输出平均电压: {result.voltages['2'].mean():.3f} V")
    print(f"输出纹波: {result.voltages['2'].max() - result.voltages['2'].min():.3f} V")

    fig = plot_tran(result, nodes=['1', '2'], title="Diode Half-Wave Rectifier")
    save_figure(fig, 'diode_rectifier.png')
    print("已保存: diode_rectifier.png")

def demo_dc_sweep():
    print("\n" + "=" * 60)
    print("示例4: DC扫描分析")
    print("=" * 60)

    netlist = """
* 二极管IV特性
V1 1 0 DC 1V
D1 1 2
R1 2 0 100
.end
"""

    circuit = Circuit()
    circuit.build_from_netlist(netlist)

    dc = DCAnalysis(circuit)
    result = dc.sweep('V1', 0, 2, 50)

    print(f"DC扫描完成: {len(result.sweep_values)} 个点")

    fig = plot_dc_sweep(result, nodes=['1', '2'], elements=['D1'],
                        title="Diode IV Characteristic")
    save_figure(fig, 'diode_dc_sweep.png')
    print("已保存: diode_dc_sweep.png")

if __name__ == '__main__':
    demo_voltage_divider()
    demo_rc_filter_ac()
    demo_diode_rectifier()
    demo_dc_sweep()

    print("\n" + "=" * 60)
    print("所有示例运行完成!")
    print("=" * 60)

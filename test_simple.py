import sys

print("Python version:", sys.version)

try:
    import numpy as np
    print("numpy version:", np.__version__)
except ImportError as e:
    print("numpy import error:", e)

try:
    from spice_simulator import Circuit
    print("Circuit import successful")
except Exception as e:
    print("Circuit import error:", e)
    import traceback
    traceback.print_exc()

try:
    netlist = """
* 分压电路
V1 1 0 DC 5V
R1 1 2 1k
R2 2 0 1k
.end
"""
    circuit = Circuit()
    circuit.build_from_netlist(netlist)
    print("Circuit built successfully")
    print("Nodes:", circuit.nodes)
    print("Ground:", circuit.ground_node)
    print("Matrix size:", circuit.matrix_size)
except Exception as e:
    print("Circuit build error:", e)
    import traceback
    traceback.print_exc()

try:
    from spice_simulator.analysis.dc import DCAnalysis
    dc = DCAnalysis(circuit)
    op = dc.operating_point()
    print("DC Analysis successful")
    print("Converged:", op.converged)
    print("Iterations:", op.iterations)
    print("Voltages:", op.voltages)
except Exception as e:
    print("DC Analysis error:", e)
    import traceback
    traceback.print_exc()

print("\nTest completed!")

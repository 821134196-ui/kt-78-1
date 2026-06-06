import numpy as np
from typing import List, Optional, Dict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_dc_sweep(result, nodes: Optional[List[str]] = None,
                  elements: Optional[List[str]] = None,
                  title: str = "DC Sweep"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if nodes:
        for node in nodes:
            if node in result.voltages:
                axes[0].plot(result.sweep_values, result.voltages[node], label=f'V({node})')
        axes[0].set_xlabel('Sweep Value')
        axes[0].set_ylabel('Voltage (V)')
        axes[0].legend()
        axes[0].grid(True)

    if elements:
        for elem in elements:
            if elem in result.currents:
                axes[1].plot(result.sweep_values, result.currents[elem], label=f'I({elem})')
        axes[1].set_xlabel('Sweep Value')
        axes[1].set_ylabel('Current (A)')
        axes[1].legend()
        axes[1].grid(True)

    plt.suptitle(title)
    plt.tight_layout()
    return fig

def plot_ac_bode(result, output_node: str, input_node: Optional[str] = None,
                 title: str = "AC Analysis - Bode Plot"):
    import numpy as np

    if input_node:
        v_out = result.voltages[output_node]
        v_in = result.voltages.get(input_node, 1.0)
        gain = v_out / v_in
    else:
        gain = result.voltages[output_node]

    mag_db = 20 * np.log10(np.abs(gain) + 1e-12)
    phase = np.angle(gain, deg=True)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    axes[0].semilogx(result.frequencies, mag_db)
    axes[0].set_ylabel('Magnitude (dB)')
    axes[0].grid(True, which='both')
    axes[0].set_title(f'Gain: {output_node}/{input_node if input_node else "input"}')

    axes[1].semilogx(result.frequencies, phase)
    axes[1].set_xlabel('Frequency (Hz)')
    axes[1].set_ylabel('Phase (deg)')
    axes[1].grid(True, which='both')

    plt.suptitle(title)
    plt.tight_layout()
    return fig

def plot_tran(result, nodes: Optional[List[str]] = None,
              elements: Optional[List[str]] = None,
              title: str = "Transient Analysis"):
    num_plots = (1 if nodes else 0) + (1 if elements else 0)
    fig, axes = plt.subplots(num_plots, 1, figsize=(12, 4 * num_plots))
    if num_plots == 1:
        axes = [axes]

    ax_idx = 0

    if nodes:
        for node in nodes:
            if node in result.voltages:
                axes[ax_idx].plot(result.times, result.voltages[node], label=f'V({node})')
        axes[ax_idx].set_ylabel('Voltage (V)')
        axes[ax_idx].legend()
        axes[ax_idx].grid(True)
        ax_idx += 1

    if elements:
        for elem in elements:
            if elem in result.currents:
                axes[ax_idx].plot(result.times, result.currents[elem], label=f'I({elem})')
        axes[ax_idx].set_xlabel('Time (s)')
        axes[ax_idx].set_ylabel('Current (A)')
        axes[ax_idx].legend()
        axes[ax_idx].grid(True)

    plt.suptitle(title)
    plt.tight_layout()
    return fig

def save_figure(fig, filepath: str) -> None:
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)

def export_to_csv(result, filepath: str, data_type: str = 'tran') -> None:
    import csv

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)

        if data_type == 'dc':
            headers = ['sweep_value']
            headers.extend([f'V({n})' for n in result.voltages.keys()])
            headers.extend([f'I({e})' for e in result.currents.keys()])
            writer.writerow(headers)

            for i, val in enumerate(result.sweep_values):
                row = [val]
                row.extend([v[i] for v in result.voltages.values()])
                row.extend([c[i] for c in result.currents.values()])
                writer.writerow(row)

        elif data_type == 'ac':
            headers = ['frequency']
            for n, v in result.voltages.items():
                headers.extend([f'V({n})_mag', f'V({n})_phase'])
            writer.writerow(headers)

            for i, freq in enumerate(result.frequencies):
                row = [freq]
                for n, v in result.voltages.items():
                    mag = 20 * np.log10(np.abs(v[i]) + 1e-12)
                    phase = np.angle(v[i], deg=True)
                    row.extend([mag, phase])
                writer.writerow(row)

        elif data_type == 'tran':
            headers = ['time']
            headers.extend([f'V({n})' for n in result.voltages.keys()])
            headers.extend([f'I({e})' for e in result.currents.keys()])
            writer.writerow(headers)

            for i, t in enumerate(result.times):
                row = [t]
                row.extend([v[i] for v in result.voltages.values()])
                row.extend([c[i] for c in result.currents.values()])
                writer.writerow(row)

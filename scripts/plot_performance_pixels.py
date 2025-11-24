#!/usr/bin/env python3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from itertools import count
import shutil
import sys
from math import sqrt
from matplotlib.ticker import FuncFormatter
CACHE_LANE_BYTES = 64

def get_class(impl):
    if 'matrix' in impl.lower():
        return 1
    elif '512' in impl.lower():
        return 3
    elif 'gemv' in impl.lower():
        return 2
    else:
        return 0

def get_size(tc_data):
    h = tc_data["input_height"].values[0]
    w = tc_data["input_width"].values[0]
    return w*h

def get_labels(sizes):
    return [f"${int(sqrt(int(s)))}^2$" for s in sizes]

# Define color gradients for each class
IMPLS_PER_CLASS = {}
_class_counters = {0: count(), 1: count(), 2: count(), 3: count()}
_class_colormaps = {
    0: plt.get_cmap("Greens"),
    1: plt.get_cmap("Oranges"),
    2: plt.get_cmap("Blues"),
    3: plt.get_cmap("Purples"),
}

def get_color(impl):
    cls = get_class(impl)
    idx = next(_class_counters[cls])
    # Use up to 10 distinct colors per class, spread evenly
    color = _class_colormaps[cls](0.3 + 0.7 * (idx % IMPLS_PER_CLASS[cls]) / max(IMPLS_PER_CLASS[cls]-1, 1))
    return color

def reset_counters():
    global _class_counters
    _class_counters = {0: count(), 1: count(), 2: count(), 3: count()}

def get_marker(impl):
    cls = get_class(impl)
    if cls == 1:
        return "s"
    elif cls == 2:
        return "D"
    elif cls == 3:
        return "^"
    else:
        return "o"

def compute_exact_cost(
    N,
    c=3,
    k=25,
    n_n=8,
    n_u=8,
    C_mult=3,
    C_add=1,
    C_div=16,
    L=4
):
    # Precompute constants
    S4 = (N**2 / 3) * (1 - 4 ** (-(L - 1)))
    S16 = (16 / 15) * N**4 * (1 - 16 ** (-L))
    K = c * (n_n + n_u)
    s4_L = (1 - 4 ** (-L))

    # Main formula:
    cost = (
        C_mult * (2 * c * k * S4 + K * S16) +
        C_add * (2 * c * k * S4 + 2 * K * S16) +
        C_div * (4 * S4 + 2 * S16 + (8 / 3) * N**2 * s4_L)
    )
    return cost

def plot_performance(ax1, df, test_cases, impls):
    p_max = 0
    for i, impl in enumerate(impls):
        impl_data = df[df["implementation"] == impl]
        sizes = [get_size(impl_data[impl_data["test_case"] == tc])
            if tc in impl_data["test_case"].values else 0
            for tc in test_cases
        ]
        performance = [impl_data[impl_data["test_case"] == tc]["ops"].values[0] /
                        impl_data[impl_data["test_case"] == tc]["cycles"].values[0] 
                 if tc in impl_data["test_case"].values else 0 
                 for tc in test_cases]

        sorted_indices = np.argsort(sizes)
        sizes = np.array(sizes)[sorted_indices]
        performance = np.array(performance)[sorted_indices]
        ax1.plot(sizes, performance, f"{get_marker(impl)}-", label=impl, color=get_color(impl))
        p_max = max(p_max, max(performance))
    print(f"Max performance: {p_max}")

    ax1.set_xlabel("Input Size (pixels)")
    ax1.set_ylabel("Ops/Cycle")
    ax1.set_title("Performance by Test Case")
    ax1.set_xticks(sizes)
    ax1.set_xticklabels(get_labels(sizes))
    ax1.legend()
    ax1.grid(True, axis="y")
    reset_counters()

def plot_speedup(ax2, df, test_cases, impls):
    baseline_data = df[df["implementation"] == "Baseline"]
    color_idx = 0
    max_speedup = 0
    for impl in impls:
        if impl != "Baseline":
            impl_data = df[df["implementation"] == impl]
            sizes = [get_size(impl_data[impl_data["test_case"] == tc])
                if tc in impl_data["test_case"].values else 0
                for tc in test_cases
            ]
            speedups = []
            for tc in test_cases:
                if tc in baseline_data["test_case"].values and tc in impl_data["test_case"].values:
                    base_cycles = baseline_data[baseline_data["test_case"] == tc]["cycles"].values[0]
                    impl_cycles = impl_data[impl_data["test_case"] == tc]["cycles"].values[0]
                    speedups.append(base_cycles / impl_cycles)
                else:
                    speedups.append(0)
            max_speedup = max(max_speedup, max(speedups))
            sorted_indices = np.argsort(sizes)
            sizes = np.array(sizes)[sorted_indices]
            speedups = np.array(speedups)[sorted_indices]
            ax2.plot(sizes, speedups, f"{get_marker(impl)}-", label=impl, color=get_color(impl))
            color_idx += 1
    print(f"Max speedup: {max_speedup}")

    ax2.set_xlabel("Input Size (pixels)")
    ax2.set_ylabel("Speedup (higher is better)")
    ax2.set_title("Speedup Relative to Baseline")
    ax2.set_xticks(sizes)
    ax2.set_xticklabels(get_labels(sizes))
    ax2.axhline(y=1, color="r", linestyle="--", alpha=0.5)
    ax2.legend()
    ax2.grid(True)
    reset_counters()

def plot_memory(ax3, df, test_cases, impls):
    gorups = {
        'Baseline': ('Baseline', 0.8),
        'Matrix AVX512': ('Matrix', 0.8),
        'GEMV AVX512': ('GEMV', 0.5),
        'GEMV AVX512 U16': ('GEMV U16', 0.9),
    }

    for impl, (label, val) in gorups.items():
        if impl in impls:
            impl_data = df[df["implementation"] == impl]
            sizes = [get_size(impl_data[impl_data["test_case"] == tc])
                if tc in impl_data["test_case"].values else 0
                for tc in test_cases
            ]
            mem_reads = [impl_data[impl_data["test_case"] == tc]["misses"].values[0]*CACHE_LANE_BYTES
                        if tc in impl_data["test_case"].values else 0 
                        for tc in test_cases]
            
            sorted_indices = np.argsort(sizes)
            sizes = np.array(sizes)[sorted_indices]
            mem_reads = np.array(mem_reads)[sorted_indices]
            ax3.plot(sizes, mem_reads, f"{get_marker(impl)}-", label=label, color=_class_colormaps[get_class(impl)](val))

    ax3.set_xlabel("Input Size (pixels)")
    ax3.set_ylabel("Memory Transfers (bytes)")
    ax3.set_title("Memory Access by Test Case")
    ax3.set_xticks(sizes)
    ax3.set_xticklabels(get_labels(sizes))
    ax3.legend()
    ax3.grid(True, axis="y")
    reset_counters()

def plot_roofline(ax4, df, test_cases, impls, empirical = False, both = False, labels = False):
    smembw_emp = 67372 * 10e6 # bytes/s measured with likwid
    smembw = 96 * 10e9 if not empirical else smembw_emp
    cycles = 4.49 * 10e9 # cycles/s
    cycles = 4.49 * 10e9 # cycles/s
    pi = 4 # ops/cycle
    pi_simd = 32 # ops/cycle
    beta = smembw / cycles

    xmax = 10**4
    ymin = 0.5
    ymax = pi_simd * 1.5
    xmin = ymin / beta
    ax4.set_ylim(ymin, ymax)
    ax4.set_xlim(xmin, xmax)

    ax4.hlines(y=pi, color='black', linestyle='-', xmin=pi/beta, xmax=xmax)
    memboundrange = np.arange(xmin, pi/beta+0.005, step=0.0001)
    plt.loglog(memboundrange, [beta*i for i in memboundrange], color='black', base=2, linestyle='-')
    
    ax4.hlines(y=pi_simd, color='black', linestyle='--', xmin=pi_simd/beta, xmax=xmax)
    memboundrange = np.arange(xmin, pi_simd/beta+0.005, step=0.0001)
    plt.loglog(memboundrange, [beta*i for i in memboundrange], color='black', base=2, linestyle='--')

    if labels:
        plt.text(10, 4 + 0.2, f"$P(n) \\leq \\pi_s$", verticalalignment='bottom', horizontalalignment='right', color='black')
        plt.text(10, 32 + 1.2, f"$P(n) \\leq \\pi_v$", verticalalignment='bottom', horizontalalignment='right', color='black')
        plt.text(0.4, 12, f"$P(n) \\leq \\beta \\cdot I(n)$", verticalalignment='bottom', horizontalalignment='right', color='black')

    if both:
        beta_emp = smembw_emp / cycles
        
        # empirical roof
        memboundrange = np.arange(xmin, pi/beta_emp+0.005, step=0.0001)
        plt.loglog(memboundrange, [beta_emp*i for i in memboundrange], color='red', base=2, linestyle='-')
        memboundrange = np.arange(xmin, pi_simd/beta_emp+0.005, step=0.0001)
        plt.loglog(memboundrange, [beta_emp*i for i in memboundrange], color='red', base=2, linestyle='--')
    
    for impl in impls:
        impl_data = df[df["implementation"] == impl]
        tc_sizes = []
        intensities = []
        performances = []
        for tc in test_cases:
            if tc <= 64: continue # the smallest test case messes with the plot
            if tc in impl_data["test_case"].values:
                tc_data = impl_data[impl_data["test_case"] == tc]
                intensity = tc_data["ops"].values[0] / (tc_data["misses"].values[0]*CACHE_LANE_BYTES)
                performance =  tc_data["ops"].values[0] / tc_data["cycles"].values[0]
                tc_sizes.append(intensity)
                intensities.append(intensity)
                performances.append(performance)
        
        # Sort by intensity for better visualization
        sorted_indices = np.argsort(tc_sizes)
        intensities = np.array(intensities)[sorted_indices]
        performances = np.array(performances)[sorted_indices]
        ax4.plot(intensities, performances, f"{get_marker(impl)}-", label=impl, color=get_color(impl))

    ax4.set_xlabel("Intensity (ops/bytes)")
    ax4.set_ylabel("Performance (ops/cycle)")
    ax4.set_title("Intensity vs Performance")
    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.legend()
    ax4.grid(True, which="both", ls="--")
    reset_counters()

def plot_roofline_focus(ax4, df, test_cases, impls, empirical = False, both = False):
    impls_512 = [i for i in impls if '512' in i]
    smembw_emp = 67372 * 10e6 # bytes/s measured with likwid
    smembw = 96 * 10e9 if not empirical else smembw_emp
    cycles = 4.49 * 10e9 # cycles/s
    pi = 4 # ops/cycle
    pi_simd = 32 # ops/cycle
    beta = smembw / cycles

    xmax = 10**1
    ymin = 3
    ymax = pi_simd * 1.5
    xmin = ymin / beta
    ax4.set_ylim(ymin, ymax)
    ax4.set_xlim(xmin, xmax)

    ax4.hlines(y=pi, color='black', linestyle='-', xmin=pi/beta, xmax=xmax)
    memboundrange = np.arange(xmin, pi/beta+0.005, step=0.0001)
    plt.loglog(memboundrange, [beta*i for i in memboundrange], color='black', base=2, linestyle='-')
    
    ax4.hlines(y=pi_simd, color='black', linestyle='--', xmin=pi_simd/beta, xmax=xmax)
    memboundrange = np.arange(xmin, pi_simd/beta+0.005, step=0.0001)
    plt.loglog(memboundrange, [beta*i for i in memboundrange], color='black', base=2, linestyle='--')
    
    if both:
        beta_emp = smembw_emp / cycles
        
        # empirical roof
        memboundrange = np.arange(xmin, pi/beta_emp+0.005, step=0.0001)
        plt.loglog(memboundrange, [beta_emp*i for i in memboundrange], color='red', base=2, linestyle='-')
        memboundrange = np.arange(xmin, pi_simd/beta_emp+0.005, step=0.0001)
        plt.loglog(memboundrange, [beta_emp*i for i in memboundrange], color='red', base=2, linestyle='--')
    
    for impl in impls:
        color = get_color(impl)
        if impl in impls_512:
            impl_data = df[df["implementation"] == impl]
            tc_sizes = []
            intensities = []
            performances = []
            for tc in test_cases:
                if tc <= 64: continue # the smallest test case messes with the plot
                if tc in impl_data["test_case"].values:
                    tc_data = impl_data[impl_data["test_case"] == tc]
                    intensity = tc_data["ops"].values[0] / (tc_data["misses"].values[0]*CACHE_LANE_BYTES)
                    performance =  tc_data["ops"].values[0] / tc_data["cycles"].values[0]
                    tc_sizes.append(tc)
                    intensities.append(intensity)
                    performances.append(performance)
        
            # Sort by intensity for better visualization
            sorted_indices = np.argsort(tc_sizes)
            intensities = np.array(intensities)[sorted_indices]
            performances = np.array(performances)[sorted_indices]
            ax4.plot(intensities, performances, f"{get_marker(impl)}-", label=impl, color=color)

    ax4.set_xlabel("Intensity (ops/bytes)")
    ax4.set_ylabel("Performance (ops/cycle)")
    ax4.set_title("Intensity vs Performance")
    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.legend(loc="upper left")
    ax4.grid(True, which="both", ls="--")
    reset_counters()

def plot_runtime(ax, df, test_cases, impls, py_baseline = False):
    cpu_freq = 4.49e9  # cycles per second

    if py_baseline:
        IMPLS_PER_CLASS[0] = IMPLS_PER_CLASS.get(0, 0) + 2
        py_time = {
            64: 156.68680572509766,
            96: 946.5506608486176,
            128: 3464.1848378181458,
        }

        py_time_TSVQ = {
            64: 1.011343240737915,
            96: 3.830543279647827,
            128: 8.927602052688599,
            160: 15.776373624801636,
            192: 27.462441444396973,
            224: 40.837254762649536,
            256: 62.829047203063965,
        }
        for data, impl in (py_time, 'Python'), (py_time_TSVQ, 'Python w/ TSVQ'):
            sizes = list(data.keys())
            runtimes = [data[s] for s in sizes]
            sizes = [s*s for s in sizes]
            sorted_indices = np.argsort(sizes)
            sizes = np.array(sizes)[sorted_indices]
            runtimes = np.array(runtimes)[sorted_indices]
            ax.plot(sizes, runtimes, f"{get_marker(impl)}-", label=impl, color=get_color(impl))
    
    for impl in impls:
        impl_data = df[df["implementation"] == impl]
        sizes = [get_size(impl_data[impl_data["test_case"] == tc])
            if tc in impl_data["test_case"].values else 0
            for tc in test_cases
        ]
        runtimes = [
            impl_data[impl_data["test_case"] == tc]["cycles"].values[0] / cpu_freq
            if tc in impl_data["test_case"].values else 0
            for tc in test_cases
        ]
        sorted_indices = np.argsort(sizes)
        sizes = np.array(sizes)[sorted_indices]
        runtimes = np.array(runtimes)[sorted_indices]
        ax.plot(sizes, runtimes, f"{get_marker(impl)}-", label=impl, color=get_color(impl))
    if py_baseline: IMPLS_PER_CLASS[0] = IMPLS_PER_CLASS.get(0, 0) - 2

    ax.set_xlabel("Input Size (pixels)")
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title("Runtime over Input Size")
    ax.set_ylim(0, 270)
    # ax.set_yscale("log")
    ax.grid(True, axis="y")
    ax.set_xticks(sizes)
    ax.set_xticklabels(get_labels(sizes))
    ax.legend()

    if py_baseline:
        # Add subplot with same data but no y_lim
        ax_inset = ax.inset_axes([0.05, 0.63, 0.3, 0.35])
        for line in ax.get_lines():
            ax_inset.plot(line.get_xdata(), line.get_ydata(), line.get_linestyle(), label=line.get_label(), color=line.get_color(), marker=line.get_marker())
        ax_inset.set_ylim(0, 3500)
        ax_inset.set_xlim(59*59, 135*135)
        ax_inset.set_xticks(sizes[:3])
        ax_inset.set_xticklabels(get_labels(sizes)[:3])
        ax_inset.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{int(x/1000)}e3' if x >= 1000 else str(int(x))))
        for label in (ax_inset.get_xticklabels() + ax_inset.get_yticklabels()):
            label.set_fontsize(10)
        ax_inset.grid(True, axis="y")
    reset_counters()

def plot_cost(ax, df, test_cases, impls):
    baseline_data = df[df["implementation"] == "Baseline"]
    sizes = [get_size(baseline_data[baseline_data["test_case"] == tc])
        if tc in baseline_data["test_case"].values else 0
        for tc in test_cases
    ]
    cycles = [baseline_data[baseline_data["test_case"] == tc]["cycles"].values[0] if tc in baseline_data["test_case"].values else 0 for tc in test_cases]
    
    sorted_indices = np.argsort(sizes)
    sizes = np.array(sizes)[sorted_indices]
    cycles = np.array(cycles)[sorted_indices]
    ax.plot(sizes, cycles, 'o-', label='Baseline Cycles', color='green')
    exact_costs = [compute_exact_cost(tc) for tc in test_cases]
    ax.plot(sizes, exact_costs, 's-', label='Exact Cost', color='blue')
    ax.set_xlabel("Input Size (pixels)")
    ax.set_ylabel("Cost/Cycles")
    ax.set_title("Baseline Cycles vs Exact Cost")
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels(get_labels(sizes))
    ax.legend()
    ax.grid(True)


def plot_all(data_path):
    # Create plots directory if it doesn't exist
    os.makedirs("plots", exist_ok=True)

    # Check if LaTeX is available
    if shutil.which("latex") is not None:
        ext = "pdf"
        plt.rcParams['text.usetex'] = True
        plt.rcParams['font.family'] = 'Computer Modern Roman'

        plt.rcParams['axes.titlesize'] = 16
        plt.rcParams['axes.labelsize'] = 16
        plt.rcParams['xtick.labelsize'] = 16
        plt.rcParams['ytick.labelsize'] = 16
    else:
        ext = "png"
        plt.rcParams['text.usetex'] = False

    # Read the CSV data
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: {data_path} not found. Run the benchmark first.")
        return
    except pd.errors.EmptyDataError:
        print(f"Error: {data_path} is empty.")
        return
    
    # Count implementations per class
    for impl in df["implementation"].unique():
        cls = get_class(impl)
        IMPLS_PER_CLASS[cls] = IMPLS_PER_CLASS.get(cls, 0) + 1

    # Create a figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

    # Get unique test cases and implementations
    test_cases = df["test_case"].unique()
    test_cases = sorted(test_cases, key=lambda tc: get_size(df[df["test_case"] == tc]));
    order = [
        'Baseline', 'ILP', 'Matrix', 'Matrix ILP', 'Matrix AVX512', 'GEMV', 'GEMV ILP',
        'GEMV AVX512', 'GEMV AVX512 T', 'GEMV AVX512 U16', 'GEMV AVX512 U16 T'
    ]
    impls = [impl for impl in order if impl in df["implementation"].unique()]
    df["impl_order"] = df["implementation"].apply(lambda x: order.index(x) if x in order else len(order))
    df = df.sort_values("impl_order").drop(columns="impl_order")

    # Plot 1: Line plot by test case (cycles)
    plot_performance(ax1, df, test_cases, impls)

    # Plot 2: Speedup relative to baseline
    plot_speedup(ax2, df, test_cases, impls)

    # Plot 3: Memory reads by test case (line plot)
    plot_memory(ax3, df, test_cases, impls)

    # Plot 4: Intensity vs Performance
    plot_roofline(ax4, df, test_cases, impls)

    # Save the combined plot
    plt.tight_layout()
    plt.savefig(f"plots/performance_plot.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

    # Save individual plots
    # Plot 1: size_v_perf
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_performance(ax, df, test_cases, impls)
    plt.tight_layout()
    plt.savefig(f"plots/size_v_perf.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

    # Plot 2: size_v_speedup
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_speedup(ax, df, test_cases, impls)
    plt.tight_layout()
    plt.savefig(f"plots/size_v_speedup.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

    # Plot 3: size_v_mem
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_memory(ax, df, test_cases, impls)
    plt.tight_layout()
    plt.savefig(f"plots/size_v_mem.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

    # Plot 4: roofline
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_roofline(ax, df, test_cases, impls)
    plt.tight_layout()
    plt.savefig(f"plots/roofline.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

    # AVX plot focused
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_roofline_focus(ax, df, test_cases, impls)
    plt.tight_layout()
    plt.savefig(f"plots/roofline_focus.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

    # Runtime plot
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_runtime(ax, df, test_cases, impls)
    plt.tight_layout()
    plt.savefig(f"plots/runtime.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

    # Runtime plot with python
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_runtime(ax, df, test_cases, impls, py_baseline=True)
    plt.tight_layout()
    plt.savefig(f"plots/runtime_py.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

    # New plot: Baseline vs Exact Cost
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_cost(ax, df, test_cases, impls)
    plt.tight_layout()
    plt.savefig(f"plots/baseline_vs_exact.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = "data/performance_data.csv"
    plot_all(data_path)
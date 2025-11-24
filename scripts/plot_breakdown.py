#!/usr/bin/env python3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from itertools import count
import shutil
import sys
from math import sqrt

def get_labels(sizes):
    return [f"${int(s)}^2$" for s in sizes]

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
    
    # df example 
    # implementation,test_case,input_width,input_height,output_width,output_height,cycles,ops,misses,mem_bytes,alloc,free,pyramid,conv,precompute,match,synthesis,
    # Baseline,64,64,64,64,64,4488271170,3382670784,12273,794560,4440,1875,503100,446370,1081335,4486682595,4488268455,
    # Baseline,96,96,96,96,96,22703072145,17123623344,10716724,1787392,4125,1515,1107180,991590,2441910,22699520715,22703070509,
    
    # Keep only rows where implementation is 'Baseline'
    df = df[df['implementation'] == 'Baseline']
    df = df.sort_values(['input_width', 'input_height']).head(2)
    
    breakdown_cols = ['alloc', 'free', 'pyramid', 'conv', 'precompute', 'match']
    test_cases = df['test_case'].astype(str)
    breakdown_data = df[breakdown_cols].div(df[breakdown_cols].sum(axis=1), axis=0) * 100
    print(breakdown_data)

    # Create stacked bar plot
    fig, ax = plt.subplots(figsize=(8, 6))
    bottom = np.zeros(len(df))
    colors = plt.cm.tab20.colors[:6]
    # colors = colors[::-1]

    for i, col in enumerate(breakdown_cols):
        ax.bar(test_cases, breakdown_data[col], bottom=bottom, label=col, color=colors[i % len(colors)])
        bottom += breakdown_data[col].values

    ax.set_xlabel('Test Case')
    ax.set_ylabel('Percentage of runtime')
    ax.set_title('Timing Breakdown')
    ax.legend(title='Component')
    ax.set_xticks(test_cases)
    ax.set_xticklabels(get_labels(test_cases))
    # Add inset axes to zoom into the first test case

    axins = ax.inset_axes([0.25, 0.25, 0.5, 0.5])  # Position of the inset in the middle of the chart
    test_case = test_cases#[0]
    zoom_data = breakdown_data#.iloc[0]
    bottom = np.zeros(len(zoom_data))
    for i, col in enumerate(breakdown_cols):
        axins.bar(test_case, zoom_data[col], bottom=bottom, label=col, color=colors[i % len(colors)])
        bottom += zoom_data[col]
    axins.set_xlim(-0.45, 1.45)  # Adjust x-axis limits to focus on the first test case
    axins.set_ylim(0, (bottom[0] - zoom_data.iloc[0][breakdown_cols[-1]]) * 1.1)  # Adjust y-axis limits
    axins.tick_params(axis='both', which='major', labelsize=16)

    # Indicate the zoomed region on the main plot
    ax.indicate_inset_zoom(axins, edgecolor="black")
    plt.tight_layout()
    plt.savefig(f"plots/timing_breakdown.{ext}")
    plt.close()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = "data/performance_data.csv"
    plot_all(data_path)
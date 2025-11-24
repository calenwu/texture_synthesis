# Fast Texture Synthesis using Tree-structured Vector Quantization
Fast implementation of the Texture Synthesis algorithm from the paper '[Fast Texture Synthesis
using Tree-structured Vector Quantization](https://dl.acm.org/doi/pdf/10.1145/344779.345009)'
by Li-Yi Wei and Marc Levoy.

## Building the project
To build the project, use the following `make` options:

- `make` - Compiles the project.
- `make run` - Compiles and runs the measurements.
- `make test` - Compiles and runs the test suites.
- `make format` - Formats the code using `clang-format` (must be installed).
- `make clean` - Removes build artifacts.

Running the project on Apple Silicon requires root privileges to read performance counters.

## Running the demo
To run the demo, simply compile the project with `make` and pass `--demo <input_path/image.jpg>`
as an argument. The demo will output the result as `out.png`.

## Performance Analysis
The project includes comprehensive performance analysis tools:

### Benchmarking
- Run benchmarks with `make run` to measure execution time and memory access patterns
- Results are stored in `data/performance_data.csv`

### Visualization
![Example Performance Plot](example_performance_plot.png)

- Generate performance plots with `make plot`
- The plots include:
  - Performance by test case (cycles)
  - Speedup relative to baseline
  - Memory access patterns by test case
  - Intensity vs Performance plots

### Intensity vs Performance Analysis
The Intensity vs Performance plots help visualize the relationship between memory access patterns and performance:
- X-axis: Memory Intensity (reads/cycle)
- Y-axis: Performance (1/cycles)
- Each implementation is shown as a separate line
- Points are sorted by intensity for better visualization

This analysis helps identify whether implementations are compute-bound or memory-bound.

## Submodules
The project uses the `simde` submodule. To update submodules after cloning:
```
git submodule update --init --recursive
```
To update submodules to their latest versions:
```
git submodule update --remote
```

## LIKWID setup
```
git clone https://github.com/RRZE-HPC/likwid.git
cd likwid
make
sudo make install
sudo modprobe msr
```
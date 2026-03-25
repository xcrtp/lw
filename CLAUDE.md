# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python-based academic research project for an undergraduate thesis on **parameter estimation under non-Gaussian noise**. The project implements various robust estimation algorithms and runs Monte Carlo simulations to evaluate their performance.

## Running the Project

```bash
# Run as a module
uv run -m lw
```

The project generates several output files in `doc/image/`: `noise_distributions.png`, `parameter_convergence.png`, `mse_vs_noise.png`, `computation_time.png`, and `experiment_results.csv`.

## Key Commands

- `uv sync` - Install dependencies from pyproject.toml
- `uv run -m lw` - Run the Monte Carlo simulation and generate visualizations

## Architecture

The codebase is organized as a Python package `lw/` with the following modules:

```
lw/
├── __init__.py      # Package exports
├── __main__.py      # Entry point for `uv run -m lw`
├── noise.py         # NonGaussianNoiseGenerator
├── model.py         # LinearRegressionModel
├── visualizer.py    # ExperimentVisualizer
└── experiment.py    # MonteCarloExperiment
```

### Classes

1. **NonGaussianNoiseGenerator** (`lw/noise.py`) - Generates different noise types: Gaussian, mixture Gaussian, impulse (Bernoulli-Gaussian), Laplace, Student-t, and alpha-stable distributions

2. **LinearRegressionModel** (`lw/model.py`) - Implements parameter estimation algorithms for linear regression y = Xθ + noise:
   - `ols_estimate()` - Ordinary Least Squares
   - `huber_estimate()` - Huber-M estimation (robust)
   - `mcc_estimate()` - Maximum Correntropy Criterion with fixed kernel width
   - `adaptive_mcc_estimate()` - Adaptive MCC with dynamic kernel width adjustment

3. **ExperimentVisualizer** (`lw/visualizer.py`) - Provides plotting functions for noise distributions, MSE performance curves, parameter convergence boxplots, and computation time comparisons

4. **MonteCarloExperiment** (`lw/experiment.py`) - Runs repeated trials to compute MSE statistics across different estimation algorithms

## Dependencies

Python 3.12+ with matplotlib, numpy, scipy, seaborn, and tqdm. The project uses a `.venv` virtual environment managed by uv.

# ADG-IGA Paper Codes

This repository contains the Python and MATLAB code and selected numerical data for *Patchwise Adaptivity for Full-Potential Electronic Structure Calculations: A Discontinuous Galerkin Isogeometric Method* by Baowei Lai and Xiaoxu Li.

## Folder Structure

- `iga_common/` contains the shared discretization, assembly, refinement, and solver code.
- `basis/` contains the code for the B-spline illustrations.
- `Example1/` contains the three-dimensional single-atom eigenvalue example.
- `Example2/`, `Example3/`, and `Example4/` contain the LiH, methane, and benzene calculations, respectively.

Each example writes its numerical results to `result/` and its figures to `figures/`.

## Requirements

Use Python 3.11 with SuiteSparse/CHOLMOD and METIS. Building `scikit-sparse` from source requires the SuiteSparse development headers and a C compiler. The MATLAB plotting scripts use MATLAB R2025a.

Install the Python dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

## Running the Examples

From the repository root, run the command for the example you want to compute.

```sh
python Example1/main.py
python Example2/scripts/run_serial.py
python Example3/scripts/run_serial.py
python Example4/run.py
```

Run the example's `figures.py` once its required data are available in `result/`.

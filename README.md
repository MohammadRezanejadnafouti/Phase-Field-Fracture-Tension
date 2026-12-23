# Phase-Field Fracture of a Single-Edge Notched Specimen in Tension

**FEniCSx implementation | Fixed mesh and adaptive mesh refinement (AMR)**

An independent numerical implementation of the single-edge notched tension benchmark presented by Miehe, Hofacker, and Welschinger (2010). The repository compares two phase-field length scales and two viscosity coefficients using both a fixed, locally refined mesh and adaptive triangular meshes. It contains the original solver scripts, mesh inputs, archived load–displacement histories, run logs, and crack-propagation figures extracted from the saved phase-field time series. To keep this GitHub edition compact, the original phase-field time series are retained in the full local archive rather than included here.

The solver is implemented directly in FEniCSx and UFL, without using the PhaseFieldX solver library. The comparison is numerical-to-numerical, rather than an experimental validation.

## 1. Benchmark problem

The specimen is a 1 mm × 1 mm square with an approximately 0.5 mm long edge notch extending from the left boundary toward its center. Coordinates are measured from the center of the specimen. A prescribed vertical displacement on the top boundary induces tensile crack propagation.

The original fixed and adaptive scripts apply the following displacement boundary conditions:

| Boundary | Horizontal displacement | Vertical displacement |
|---|---|---|
| Top ($y=0.5$ mm) | $u_x=0$ | $u_y=\bar{u}$ |
| Bottom ($y=-0.5$ mm) | Free, except at the bottom-left corner | $u_y=0$ |
| Bottom-left corner | $u_x=0$ | $u_y=0$ |
| Remaining boundaries, including notch faces | Natural mechanical boundary conditions | Natural mechanical boundary conditions |

The crack is represented by the notch geometry and a scalar phase field $d$, initialized to zero. Natural no-flux phase-field boundary conditions are used; the scripts impose no essential phase-field boundary conditions.

### Model parameters

| Parameter | Value |
|---|---:|
| First Lamé parameter, $\lambda$ | 121.15 kN/mm² |
| Shear modulus, $\mu$ | 80.77 kN/mm² |
| Critical fracture energy, $G_c$ | 0.0027 kN/mm |
| Length scale, $\ell$ | 0.0150 or 0.0075 mm |
| Viscosity coefficient, $\eta$ | 0 or $10^{-6}$ kN·s/mm² (nominal benchmark units) |
| Residual stiffness, $k$ | $10^{-8}$ |
| Body force | Zero |
| Initial fixed mesh | 9,990 triangular cells, 5,089 nodes |
| Initial adaptive mesh | 1,936 triangular cells, 1,029 nodes |
| AMR target cell size | 0.0025 mm |

## 2. Governing equations

The displacement vector is $\mathbf{u}$, the infinitesimal strain tensor is $\boldsymbol{\varepsilon}$, and the Cauchy stress tensor is $\boldsymbol{\sigma}$. The scalar phase field convention is $d=0$ for intact material and $d=1$ for fully fractured material.

$$
\boldsymbol{\varepsilon}(\mathbf{u})
=\frac{1}{2}\left(\boldsymbol{\nabla}\mathbf{u}+(\boldsymbol{\nabla}\mathbf{u})^T\right).
$$

The elastic strain energy is decomposed using the positive and negative parts of the principal strains:

$$
\psi^{\pm}(\boldsymbol{\varepsilon})
=\frac{\lambda}{2}\left\langle\mathrm{tr}(\boldsymbol{\varepsilon})\right\rangle_{\pm}^{2}
+\mu\sum_{i=1}^{2}\langle\varepsilon_i\rangle_{\pm}^{2},
\qquad
\langle a\rangle_{\pm}=\frac{a\pm|a|}{2}.
$$

Here, $\varepsilon_i$ denotes a scalar principal strain. The code evaluates the two principal strains analytically, with a small regularization under the square root.

Only the tensile energy is degraded:

$$
g(d)=(1-d)^2+k,
\qquad
\psi_{\mathrm{el}}(\boldsymbol{\varepsilon},d)
=g(d)\psi^{+}(\boldsymbol{\varepsilon})+\psi^{-}(\boldsymbol{\varepsilon}).
$$

The mechanical problem uses

$$
\boldsymbol{\sigma}=\frac{\partial\psi_{\mathrm{el}}}{\partial\boldsymbol{\varepsilon}},
\qquad
\boldsymbol{\nabla}\cdot\boldsymbol{\sigma}+\mathbf{b}=\mathbf{0}.
$$

The AT2 crack-surface density is

$$
\gamma_{\ell}(d,\boldsymbol{\nabla} d)=\frac{d^2}{2\ell}+\frac{\ell}{2}\boldsymbol{\nabla} d\cdot\boldsymbol{\nabla} d.
$$

A history field drives fracture. In each load step the implemented history update uses the **previous** displacement field; the maximum expression is projected onto a discontinuous piecewise-constant space:

$$
H_n=\mathcal{P}_{\mathrm{DG0}}\left[\max\left(H_{n-1},\psi^{+}(\boldsymbol{\varepsilon}(\mathbf{u}_{n-1}))\right)\right].
$$

For a given history field and previous damage $d_{n-1}$, the implemented linear phase-field weak form is: find $d_n$ such that for all scalar test functions $q$,

$$
\begin{aligned}
\int_{\Omega}\left[
G_c\ell\,\boldsymbol{\nabla} q\cdot\boldsymbol{\nabla} d_n
+\left(\frac{G_c}{\ell}+2H_n+\frac{\eta}{\tau}\right)q\,d_n
\right]d\Omega
&=\int_{\Omega}\left(2H_n+\frac{\eta}{\tau}d_{n-1}\right)q\,d\Omega.
\end{aligned}
$$

The archived scripts set the viscosity denominator $\tau$ equal to the current prescribed displacement increment numerically. This is a particular pseudo-time convention in these runs, not an independently specified physical loading-rate law. When $\eta=0$, the viscosity term vanishes.

### Finite element and solution strategy

- Continuous first-order vector Lagrange space for $\mathbf{u}$.
- Continuous first-order scalar Lagrange space for $d$.
- Discontinuous zero-order space for $H$.
- Linear history projection, linear phase-field solve, then nonlinear mechanical solve with the updated damage held fixed.
- PETSc SNES Newton solver for mechanics; assembled residual and Jacobian obtained by UFL differentiation. Linear subproblems use PETSc LU/MUMPS.
- The load is the magnitude of the assembled vertical reaction on the prescribed top displacement DOFs.

The fixed-mesh algorithm performs one split sequence per load step. The adaptive variant repeats the sequence within a load step when refinement is needed; this is not a general alternating-minimization residual convergence loop.

## 3. Loading protocol and case matrix

For the first 500 load steps, the prescribed increment is $10^{-5}$ mm; subsequent increments are $10^{-6}$ mm.

| Strategy | $\ell$ (mm) | $\eta$ | Load steps | Final displacement (mm) |
|---|---:|---:|---:|---:|
| Fixed | 0.0150 | 0 | 2,000 | 0.0065 |
| Fixed | 0.0150 | $10^{-6}$ | 2,000 | 0.0065 |
| Fixed | 0.0075 | 0 | 2,000 | 0.0065 |
| Fixed | 0.0075 | $10^{-6}$ | 2,000 | 0.0065 |
| AMR | 0.0150 | 0 | 1,600 | 0.0061 |
| AMR | 0.0150 | $10^{-6}$ | 1,600 | 0.0061 |
| AMR | 0.0075 | 0 | 1,800 | 0.0063 |
| AMR | 0.0075 | $10^{-6}$ | 1,800 | 0.0063 |

The fixed mesh is locally refined in advance along the anticipated crack path and is kept unchanged throughout each simulation. It is **not** a spatially uniform mesh.

## 4. Adaptive mesh refinement

In the adaptive runs, each load step checks cells for refinement after the split solve. Let $\Delta H_K$ be the nonnegative DG0 history increment, $\psi_K^+$ the tensile energy interpolated into DG0, and $d_K$ the phase field interpolated into DG0. Their global maxima are evaluated over the MPI ranks.

A candidate cell $K$ is marked when

$$
\begin{aligned}
M_K={}&\left[
\left(\Delta H_K>0.50\max\Delta H\right)
\land\left(\psi_K^+>0.80\max\psi^+\right)
\;\lor\;(d_K>0.50)
\right]\\
&\land\;(d_K<0.95)
\;\land\;\left(h_K>0.0025\,(1+10^{-12})\;\mathrm{mm}\right).
\end{aligned}
$$

The relative history and energy tests are enabled only when their respective global maxima are positive. The cell size $h_K$ is computed by DOLFINx. DG0 interpolation supplies cell indicators; it is not an explicit cell-average integration. Restricting $d_K$ below 0.95 avoids repeatedly targeting the already highly damaged crack wake.

The adaptive workflow is:

1. Solve for $H$, $d$ and $\mathbf{u}$ at the current prescribed load.
2. Identify marked cells and refine their incident edges using DOLFINx triangular-mesh refinement.
3. Recreate the finite element spaces and transfer the current and previous solution fields by nonmatching-mesh interpolation.
4. Rebuild the constants, geometry-based displacement boundary conditions, and variational problems.
5. Resolve at the same displacement and repeat until no eligible marked cells remain.
6. Save the load reaction and advance to the next prescribed displacement.

A uniquely named mesh is written with every saved AMR phase-field output, so the XDMF time series retains the changing topology.

## 5. Load–displacement response

The following four original figures compare the two viscosity cases with the published Miehe reference response. The supplied PNGs are preserved without editing or replotting. The reference curve source coordinates were not supplied; the overlay is therefore a visual benchmark comparison, not a quantified error against the paper.

### Length scale: 0.0150 mm

| Fixed mesh | Adaptive mesh |
|---|---|
| ![Fixed mesh load–displacement, ell 0.0150](figures/fixed_tension_ell_00150_load_displacement.png) | ![AMR load–displacement, ell 0.0150](figures/amr_tension_ell_00150_load_displacement.png) |

### Length scale: 0.0075 mm

| Fixed mesh | Adaptive mesh |
|---|---|
| ![Fixed mesh load–displacement, ell 0.0075](figures/fixed_tension_ell_00075_load_displacement.png) | ![AMR load–displacement, ell 0.0075](figures/amr_tension_ell_00075_load_displacement.png) |

### Peak load comparison

Values are calculated from every load step in the archived CSV files, not estimated from images. Relative difference is the absolute AMR–fixed difference divided by the fixed-mesh peak.

| $\ell$ (mm) | $\eta$ | Fixed peak (kN) | AMR peak (kN) | Fixed peak displacement (mm) | AMR peak displacement (mm) | Peak load difference |
|---|---:|---:|---:|---:|---:|---:|
| 0.0150 | 0 | 0.705502 | 0.706065 | 0.005605 | 0.005592 | 0.080% |
| 0.0150 | $10^{-6}$ | 0.707587 | 0.707996 | 0.005629 | 0.005608 | 0.058% |
| 0.0075 | 0 | 0.746588 | 0.747768 | 0.005687 | 0.005658 | 0.158% |
| 0.0075 | $10^{-6}$ | 0.748139 | 0.748613 | 0.005702 | 0.005688 | 0.063% |

The fixed and adaptive solutions agree closely in peak load for the four tested parameter combinations. A smaller length scale produces a higher peak load in these runs. The viscous and inviscid calculations both capture the abrupt post-peak loss of load-carrying capacity; positive viscosity slightly delays the peak relative to the corresponding inviscid runs.

## 6. Crack propagation and mesh evolution

Snapshots are extracted from the actual saved nodal phase-field values and triangular connectivity for $\eta=10^{-6}$, at the prescribed displacement values used in Fig. 8 of Miehe et al. (2010). The top row shows $d$ and the bottom row shows the corresponding mesh. All panels use the same physical domain bounds and a color scale from 0 to 1. Values slightly outside this interval are saturated only in the visualization, not altered in the original local simulation data.

### Length scale: 0.0150 mm

Displacements: 0.0057, 0.0059, and 0.0061 mm.

**Fixed mesh**

![Fixed mesh crack and mesh evolution, ell 0.0150](figures/fixed_tension_ell_00150_eta_1e-6_snapshots.png)

**Adaptive mesh**

![AMR crack and mesh evolution, ell 0.0150](figures/amr_tension_ell_00150_eta_1e-6_snapshots.png)

### Length scale: 0.0075 mm

Displacements: 0.0057, 0.0059, and 0.0063 mm.

**Fixed mesh**

![Fixed mesh crack and mesh evolution, ell 0.0075](figures/fixed_tension_ell_00075_eta_1e-6_snapshots.png)

**Adaptive mesh**

![AMR crack and mesh evolution, ell 0.0075](figures/amr_tension_ell_00075_eta_1e-6_snapshots.png)

Both mesh strategies produce approximately horizontal crack propagation from the notch tip. The adaptive images show the growth of the refined zone along the advancing crack, whereas the fixed-mesh images retain the same pre-refined strip.

### Mesh sizes at the snapshot displacements ($\eta=10^{-6}$)

| $\ell$ (mm) | Displacement (mm) | Fixed triangles | Adaptive triangles |
|---|---:|---:|---:|
| 0.0150 | 0.0057 | 9,990 | 7,226 |
| 0.0150 | 0.0059 | 9,990 | 22,058 |
| 0.0150 | 0.0061 | 9,990 | 38,318 |
| 0.0075 | 0.0057 | 9,990 | 2,209 |
| 0.0075 | 0.0059 | 9,990 | 7,497 |
| 0.0075 | 0.0063 | 9,990 | 22,449 |

### Final mesh sizes and recorded elapsed time

| $\ell$ (mm) | $\eta$ | Fixed final cells | AMR final cells | Fixed time (s) | AMR time (s) |
|---|---:|---:|---:|---:|---:|
| 0.0150 | 0 | 9,990 | 39,092 | 81.10 | 1602.28 |
| 0.0150 | $10^{-6}$ | 9,990 | 38,318 | 78.88 | 626.19 |
| 0.0075 | 0 | 9,990 | 23,241 | 80.77 | 761.54 |
| 0.0075 | $10^{-6}$ | 9,990 | 22,449 | 81.93 | 276.88 |

AMR starts from approximately 80.6% fewer triangular cells than the fixed mesh, but ends with more cells in every recorded adaptive case. The reported times are taken from the original run logs; different final displacements and unverified hardware/process settings prevent a controlled performance comparison. No speedup is claimed.

## 7. Repository structure

Each case directory is self-contained for the original solver. The eight original Python files and their mesh inputs are preserved byte-for-byte.

```text
Phase-Field-Fracture-Tension/
├── README.md
├── THIRD_PARTY_NOTICE.md
├── fixed_mesh/
│   ├── ell_00150_eta_0/
│   ├── ell_00150_eta_1e-6/
│   ├── ell_00075_eta_0/
│   └── ell_00075_eta_1e-6/
├── adaptive_mesh/
│   ├── ell_00150_eta_0/
│   ├── ell_00150_eta_1e-6/
│   ├── ell_00075_eta_0/
│   └── ell_00075_eta_1e-6/
├── figures/       # Eight original/extracted figures
└── summary/       # Numerical tables and original file checksums
```

Within each case:

- `Miehe_ell_..._eta_....py`: original FEniCSx solver.
- `mesh.msh`: the input mesh used in the archived run.
- `model_problem_2_mesh.xdmf/.h5` and `model_problem_2_facets.xdmf/.h5`: original converted mesh and boundary tags; the solver also recreates them from `mesh.msh`.
- `mesh.geo` (fixed cases only): a later standalone reconstruction of the geometry and refinement layout; it is not guaranteed to regenerate the exact archived mesh.
- `archived_results/load_displacement.csv` and `archived_results/run_log.txt`: unmodified simulation outputs.
- The six original phase-field XDMF/HDF5 time-series pairs (all four AMR runs and the two viscous fixed runs) are omitted from this compact GitHub edition. They are preserved separately in the full local archive. The supplied phase-field and mesh snapshots, snapshot-summary CSV files, and load–displacement histories are retained here. The other fixed phase-field time series and displacement/history field time series were not supplied.

| Length scale and viscosity | Fixed-mesh case | Adaptive-mesh case |
|---|---|---|
| 0.0150, 0 | [Fixed](fixed_mesh/ell_00150_eta_0) | [AMR](adaptive_mesh/ell_00150_eta_0) |
| 0.0150, 1e-6 | [Fixed](fixed_mesh/ell_00150_eta_1e-6) | [AMR](adaptive_mesh/ell_00150_eta_1e-6) |
| 0.0075, 0 | [Fixed](fixed_mesh/ell_00075_eta_0) | [AMR](adaptive_mesh/ell_00075_eta_0) |
| 0.0075, 1e-6 | [Fixed](fixed_mesh/ell_00075_eta_1e-6) | [AMR](adaptive_mesh/ell_00075_eta_1e-6) |

Machine-readable summaries: [case comparison](summary/case_summary.csv), [fixed snapshots](summary/fixed_snapshot_summary.csv), [AMR snapshots](summary/amr_snapshot_summary.csv), and [included original solver/input/output SHA-256 checksums](summary/original_file_sha256.csv).

## 8. Running a model and viewing results

Use a working FEniCSx environment with the DOLFINx 0.10-style nonlinear PETSc API (the archived scripts do not record a complete dependency lockfile). Required components are DOLFINx, UFL, NumPy, meshio with HDF5 support, mpi4py, petsc4py, PETSc with MUMPS, and Matplotlib. Gmsh is needed only to generate a new mesh from a geometry script; the original MSH inputs are included. The original scripts were developed for FEniCSx and do not require the PhaseFieldX Python package.

**From the repository root**, run one model from its own case directory, because scripts use relative input and output paths.

Fixed mesh example:

```bash
cd fixed_mesh/ell_00150_eta_1e-6
python Miehe_ell_00150_eta_1e-6.py
```

AMR example (start again from the repository root):

```bash
cd adaptive_mesh/ell_00150_eta_1e-6
python Miehe_ell_00150_eta_1e-6.py
```

The new output directory is named `Miehe_ell_00150_eta_1e-6` for these examples. It is deliberately separate from `archived_results/`. Run on a working copy if exact preservation of the converted input files is important; the conversion step overwrites the two mesh/facet XDMF/HDF5 pairs in the case directory. The scripts were not rerun in preparing this archive.

To inspect crack evolution directly without rerunning, use the included snapshot figures. For interactive inspection in ParaView, obtain the matching `d.xdmf` and `d.h5` pair from the full local archive, keep both files together, and open `d.xdmf`. Alternatively, rerun a model to produce a new phase-field time series. The time coordinate in each output is the applied displacement in mm, not independently measured physical time. Select the scalar field `d`, set its color range to [0, 1], and use Surface With Edges to display the mesh.

## 9. Scope and numerical limitations

- The eight solvers and previously generated benchmark comparison plots are retained unchanged. The new snapshot images and summary tables are post-processing of the existing numerical data.
- The phase field is solved without an explicit bound-constrained optimization or clipping step. Small negative values and values above one appear in the stored output; the original values and run logs are preserved.
- History-based irreversibility and interpolation on changing meshes are implemented as in the supplied scripts, rather than enforced through a strict pointwise inequality constraint.
- Agreement between the two mesh strategies is not a formal mesh-convergence analysis and does not establish an exact analytical or experimental solution.
- The original mesh provenance and the third-party attribution are described in [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md).

## 10. References

1. C. Miehe, M. Hofacker, and F. Welschinger (2010). *A phase field model for rate-independent crack propagation: Robust algorithmic implementation based on operator splits.* Computer Methods in Applied Mechanics and Engineering. https://doi.org/10.1016/j.cma.2010.04.011. Single-edge notched tension test, Fig. 8.
2. M. Castillón (2025). *PhaseFieldX: An Open-Source Framework for Advanced Phase-Field Simulations.* Journal of Open Source Software, 10(108), 7307. https://doi.org/10.21105/joss.07307. The supplied fixed-mesh geometry reconstruction identifies PhaseFieldX as a mesh resource; the numerical solver here is independent of that package.
3. [FEniCSx project](https://fenicsproject.org/) — finite element implementation framework.

## Author

**Mohammad Rezanejadnafouti**  
PhD student, Department of Civil Engineering  
Case Western Reserve University  
mxr861@case.edu

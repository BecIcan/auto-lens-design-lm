# Order-topology-aware Levenberg–Marquardt design of annular harmonic optical systems

**Jianying Chen**, **Qu Su**, **Bin Fan**

English · [中文](README.zh-CN.md)

Annular lenses with similar geometric spot sizes can produce very different image contrast. **EADLD** refines the whole lens while constraining the difference in mean optical path length (OPL) between adjacent zones for on-axis rays at the design wavelength.

![USAF 1951 target, simulated images, point spread functions and on-axis MTF with and without OPL constraints](docs/assets/branch_imaging_550nm.png)

**Image contrast · Fig. S22.** At 550 nm on axis, the mean simulated MTF at 50 lp/mm rose from **0.058 to 0.808** across five paired starts. The target images share a linear intensity scale. The effect depends on wavelength: at 656.3 nm, the same metric fell from 0.048 to 0.010.

## What changes when the OPL branches are enforced?

For a 100 mm, f/5.6 singlet with 25 zones and harmonic order *M* = 29, the two annular designs share the same starting prescription and 77 free parameters. Only the constrained design enforces the OPL equalities during final refinement.

<p align="center">
  <img src="docs/assets/singlet_comparison.png" width="610" alt="Geometric spots, performance metrics and annular surface profiles for the matched singlet comparison">
</p>

**Singlet comparison · Fig. 3.** The geometric RMS radii averaged over 48 held-out field–wavelength pairs were **4.258 and 4.289 µm**. The five-run mean of the maximum absolute branch error fell from **138.82 µm to 4.57 nm**. The conventional asphere has 11 variables and serves as a separate architecture reference.

## Design workflow

![Glass and order screening followed by fixed-topology constrained LM refinement](docs/assets/design_workflow.png)

**Method · Fig. 1.** The harmonic order sets the annular boundaries and zone count. The outer stage checks the minimum zone width and ranks feasible glass–order pairs by increasing maximum endpoint detuning. At fixed boundaries, LM jointly refines the facet and refractive parameters using complete-system ray tracing.

The singlet catalog screen covers 104 Ohara glasses and 51 orders (*M* = 10–60). Of 5,304 pairs, 5,096 meet the 20 µm width requirement. The paired optimization study uses a separate fixed-glass shortlist, not a ranking of 5,304 optimized lenses.

## Run the examples

From the repository root, using Python 3.10 or later:

```sh
python -m pip install -e ".[dev,web]"
python examples/audit_paper_demos.py
```

These examples use a separate evaluation grid. The f/8 demo singlet is distinct from the f/5.6 singlet in Fig. 3.

## Demos

The singlet, Cooke triplet, and four-element C-mount cases are included. Final values use an independent 11-field × 9-wavelength audit with deterministic 96×32 pupil sampling.

| Case | Specification | Optimized annular topology | Mean RMS / µm | Worst RMS / µm | Minimum throughput |
|---|---|---|---:|---:|---:|
| [Singlet](configs/demo_cases/designs/singlet_final.yml) | EFL 100 mm · F/8 · ±1° | Rear surface, M=30, **12 zones** | 5.981 | 15.616 | 0.99580 |
| [Cooke triplet](configs/paper_demos/designs/triplet_postrefine_100.yml) | EFL 100 mm · F/2.8 · ±5° | Element 2 front, M=90, **41 zones** | 7.951 | 19.049 | 1.00000 |
| [Four-element C-mount](configs/demo_cases/designs/four_element_final.yml) | EFL 28 mm · F/2 · ±15.88° | Element 4 front, M=30, **19 zones** | 3.390 | 8.834 | 0.98655 |

<details>
<summary>Cooke triplet animation and spot diagram</summary>

### Multi-Element Optimization

The public example optimizes the annular front surface of the second element in a Cooke triplet.

![Cooke triplet automatic optimization](docs/assets/multi_element_optimization.gif)

![Optimized three-field spot diagram](docs/assets/multi_element_spot_diagram.png)

```powershell
python examples/run_multi_element.py
```

</details>

<details>
<summary>Optical model, optimizers and CODE V comparison</summary>

### Optical Model

Each annular zone uses a local sag profile:

$$
z_i(r)=\left(\frac{c}{2}+\Delta A_{1,i}\right)r^2+A_{2,i}r^4+\Delta Z_i,
\quad r\in(R_{i-1},R_i].
$$

Adjacent zones follow the full-system optical-path branch at design wavelength $\lambda_0$:

$$
\bar L_{i+1}-\bar L_i=M\lambda_0.
$$

RayWave evaluates the complex field by direct pupil summation:

$$
U(P)=\sum_j w_jK_j(P)e^{ikL_j(P)},\qquad \mathrm{PSF}(P)=|U(P)|^2.
$$

Constrained LM solves a feasible step in the null space $N$:

$$
\min_y\left\|r+J(\Delta x_p+Ny)\right\|_2^2+
\lambda\left\|D(\Delta x_p+Ny)\right\|_2^2,
\qquad A\Delta x_p=-c.
$$

### First- vs Second-Order Optimization

Five matched near-zero-power seeds, identical residuals and topology, 300 steps:

| Method | Order | 3×3 mean RMS / µm | 99-node mean RMS / µm | 48-node mean RMS / µm | 48-node worst RMS / µm |
|---|---|---:|---:|---:|---:|
| Adam | First-order | 5.195 ± 0.070 | 3.821 ± 0.075 | 3.301 | 5.544 |
| LM | Gauss–Newton | 5.563 ± 0.096 | 4.260 ± 0.042 | 3.926 | 5.956 |

### CODE V–RayWave PSF Validation

CODE V FFT PSF and EADLD RayWave use the same prescription, aperture, sampling, and image grid.

![CODE V and RayWave PSF validation](docs/assets/codev_raywave_psf.png)

| Wavelength / nm | PSF NRMSE | CODE V Strehl | RayWave Strehl | Strehl difference |
|---:|---:|---:|---:|---:|
| 486.1 | 0.0350 | 0.07694 | 0.07690 | −0.00004 |
| 550.0 | 0.0337 | 0.20753 | 0.20655 | −0.00097 |
| 656.3 | 0.0179 | 0.04831 | 0.04929 | +0.00098 |

RayWave check:

```powershell
python -m eadld.main test -c configs/raywave_zonal/defaults.yml -c configs/raywave_zonal/designs/visible_f100_f2_m480.yml -c configs/raywave_zonal/wave.yml
```

</details>

<details>
<summary>Separate project: neural starting-point generation</summary>

### Initial Structure Generation

Starting structures are produced by a compact conditional network with structural
priors, then traced directly in EADLD. No optimization is applied after generation.
Network details and weights remain private.

74 mm · F/2.8 · ±6.17° · 435–656 nm · 8 elements

![Generated initial structure](docs/assets/initial_structure_layout.png)

![Generated initial-structure spot diagram](docs/assets/initial_structure_spots.png)

Mean/worst RMS: 9.97/12.09 µm. Valid rays: 100%.

</details>

EADLD (End-to-End Auto Diffractive Lens Design) builds on [EISOPTX](https://light.princeton.edu/generalized-aberrations). See the [MIT license](LICENSE).

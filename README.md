# Colloid Electrophoresis Figure Reproduction Package

This repository contains publication-ready figure scripts and generated data for the
Perspective manuscript on the mechanistic contrast between free-solution electrophoresis
and gel electrophoresis of colloids and DNA nanostructures.

## Repository layout

- `src/electrokinetics.py` - shared physical models and helper functions
- `src/plot_fig01_overview.py` - overview schematic (free solution vs gel vs centrifugation)
- `src/plot_fig02_screening.py` - Debye screening and zeta-potential figure
- `src/plot_fig03_henry.py` - Henry crossover and ionic-strength dependence
- `src/plot_fig04_flow.py` - force-free flow signature and plug-flow comparison
- `src/plot_fig05_obstacle_model.py` - minimal hindrance model for obstacle-dominated transport
- `src/plot_fig06_cases.py` - materials-oriented design/interpretation figure
- `src/make_all_figures.py` - convenience runner
- `figures/` - generated PDF/PNG figures
- `data/generated/` - CSV files used to build the plotted curves

## Environment

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce all figures

From the repository root:

```bash
python src/make_all_figures.py
```

All scripts save vector PDF figures to `figures/`, then render companion PNG previews from the PDF output when `pdftoppm` (Poppler) is available. If `pdftoppm` is absent, the scripts fall back to Matplotlib PNG export. Curve data used in the computational panels are exported as CSV files under `data/generated/`.

## Notes on the models

The scripts intentionally separate three levels of description.

1. **Electrical double layer / free-solution electrokinetics**
   - Debye length:
     \[
     \lambda_D = \sqrt{\frac{\varepsilon_r\varepsilon_0 k_B T}{2 N_A e^2 I}}
     \]
     for a symmetric monovalent electrolyte.
   - Linearized planar potential:
     \[
     \psi(x)=\psi_0\exp(-x/\lambda_D).
     \]
   - Henry mobility:
     \[
     \mu_e = \frac{2\varepsilon\zeta}{3\eta} f(\kappa a)
     \]
     where `f(κa)` is implemented with the rational approximation attributed to
     Swan and Furst, which reproduces Henry's function to high accuracy in the
     low-potential spherical-particle limit.

2. **Force-free outer flow**
   - The far field of electrophoresis is plotted as an \(r^{-3}\) decay to
     emphasize the source-dipole-like character of the flow, in contrast with
     the \(r^{-1}\) Stokeslet of a forced particle.

3. **Obstacle-dominated transport**
   - Figure 5 uses a deliberately minimal transmission model, not a universal
     gel-electrophoresis law:
     \[
     T(\xi,s)=\Theta(\xi-s)\left(1-\frac{s}{\xi}\right)^2.
     \]
     Here \(\xi\) is a pore throat size and \(s\) is the effective projected
     span of the object. The purpose is to show why pore statistics, orientation,
     and defects immediately restore geometry dependence once structured media are
     introduced.

## Literature anchors used while preparing the figures

- Smoluchowski, 1903.
- Henry, 1931.
- Morrison, 1970.
- O'Brien and White, 1978.
- Anderson, 1989.
- Solomentsev and Anderson, 1994.
- Swan and Furst, 2012.
- Jayaraman, Klaseboer, and Chan, 2019.
- Klaseboer and Chan, 2020.
- Viovy, 2000.
- Dorfman, 2010.
- Fu, Yoo, and Han, 2006.
- Wickham et al., 2020.
- Lin et al., 2013.
- Comiskey et al., 1998.

## Caveat

The structured-medium figure is meant as a transparent mechanistic visualizer.
It should be interpreted as a minimal calculation that explains *why* shape and
defect sensitivity arise in gels, not as a direct quantitative fit to any single
agarose or polyacrylamide system.

## Font note
Figure legends use a 9 pt Arial-first sans-serif stack in the plotting scripts. In environments where Arial is unavailable, the code falls back automatically to Arimo, Liberation Sans, Nimbus Sans, or DejaVu Sans.

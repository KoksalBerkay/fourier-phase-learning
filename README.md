# Sharp Statistical Learning Thresholds for Fourier-Phase Classification under Cyclic Stationarity

Köksal Berkay Denktaş · [ORCID](https://orcid.org/0009-0008-9261-1007) · [Manuscript](paper/Denktas%20-%20Sharp%20Statistical%20Learning%20Thresholds%20for%20Fourier-Phase%20Classification%20under%20Cyclic%20Stationarity.pdf)
[Zenodo preprint](https://doi.org/10.5281/zenodo.25723863)

Two classes of signals have the same covariance and the same Fourier magnitudes. In the positive class I deform the phase of one unknown mode by a known sine map and a random quarter turn. How many positive examples reveal the mode? What changes if each signal also undergoes a fresh, unobserved uniform cyclic shift?

I analyze a known-basis specialization of [Ricci, Merger and Goldt](https://proceedings.mlr.press/v306/ricci26a.html). For M candidates with a common angular law the first-order threshold is log(M)/d under the variance condition of Theorem 3.1. Here d is forward KL divergence from the uniform phase. Under the additional hypotheses in Section 3, detection, recovery and prediction relative to the known-mode advantage have the same Gaussian window. The oracle advantage itself can vanish.

For shift order L = lcm(4, N/gcd(N,k)), the order of d depends on the deformation strength ε.

| Regime | Forward divergence as L grows |
| --- | --- |
| 0 < ε < 1 | exp(−2aL)/L up to a constant, with a > 0 given in Theorem 5.2 |
| ε = 1 | (2√2/3)/√L to leading order |
| ε > 1 | log(L)/(π√(ε²−1)L) to leading order |

I give the constants, analyze the transition for bounded L(ε−1), and construct bounded scans that attain the sample orders for fixed ε. For the full heterogeneous spectrum I prove a first-order minimax recovery threshold. I make no claim of a common critical window there, or of a training guarantee for neural networks.

## Reproduction

Run from the repository root. With TeX Live 2026, [build.sh](build.sh) compiles [main.tex](paper/main.tex) using [references.bib](paper/references.bib) and the supplied vector figures. It writes paper/main.pdf and checks the final logs.

```sh
./build.sh
```

With Lean 4.36.0 and the Mathlib revision in [lakefile.toml](lakefile.toml), run the following in a fresh checkout.

```sh
lake exe cache get
lake build
lake env lean AxiomAudit.lean
```

[FourierRecovery.lean](FourierRecovery.lean) contains five formal results. The first two bound the single-column contribution and uniform-prior success of randomized decoders. The third bounds maximum-likelihood success from below using the competing first moments. The fourth transfers matching tail limits by squeezing. The fifth proves KL contraction for averages of measure-preserving copies. The application to Fourier rotations, the central limit theorem hypotheses, the prediction and detection analysis, the polynomial norm, the singularities and the asymptotic constants are proved in the paper.

### Numerical illustrations

I include the original [fixed](data/phase_checks.json) and [moving](data/crossover_checks.json) results. Use Python 3.12 and the [pinned packages](requirements.txt). The scripts need no training data or GPU. Run the integration scripts with assertions enabled. Each writes a new JSON beside its source and refuses to overwrite it. Use a fresh copy for a second run.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/check_constants.py
python experiments/check_phase.py
python experiments/check_crossover.py
python experiments/compare.py
SOURCE_DATE_EPOCH=1798416000 python make_figures.py
```

Each integration checks a 300-second budget between rows. Check the completion flag before interpreting a run. The comparison checks grid identity, flags and selected divergence estimates against the supplied data. The plot script checks the original file hashes and draws from data/, independently of the new estimates.

Table 2 reports resolution separately for each panel. Of 35 singular fixed-law rows, 18 failed the joint criterion. Two of 18 finite-window requests exceeded the sample cap. All 9 cubic and 24 moving rows passed their own criteria. These diagnostics do not certify error bounds. Rounding can merge nearly coincident fold breakpoints on systems with different long-double precision. For ε = 0.5 and L = 1024 use logD because D underflows. See Section 8 for the numerical conventions.

## Attribution

See [CITATION.cff](CITATION.cff) and the [CC BY 4.0 license](LICENSE). I describe the computational assistance used in the declaration before the references.

# Learning-Augmented Algorithms for Online Vertex Cover

**Tianhang Lu, Runtian Ren, Shengcai Liu**

Guangdong Provincial Key Laboratory of Brain-Inspired Intelligent Computation, Department of Computer Science and Engineering, Southern University of Science and Technology, Shenzhen 518055, China

Contact: `liusc3@sustech.edu.cn`

[Overview](#overview) · [Key Results](#key-results) · [Repository Structure](#repository-structure) · [Quick Start](#quick-start) · [Reproducibility](#reproducibility) · [Citation](#citation)

---

## Overview

Code, datasets and recorded experiment results for **[Learning-Augmented Algorithms for Online Vertex Cover](https://arxiv.org/abs/2606.22831)** (AAAI 2027).

The updated extended manuscript and its source are included in [`paper/`](paper/), including the additional heavy-tailed vertex-weight experiments.

The paper studies online weighted vertex cover with local binary advice. Vertices arrive over time, and an algorithm must maintain a feasible cover through irrevocable selections. Advice chooses between selecting the arriving vertex and selecting its revealed neighbors. The implementation covers bipartite and general graphs, exact offline benchmarks, perturbed advice, online algorithms and publication figures.

---

## Key Results

For a tradeoff parameter $\lambda\in(0,1)$:

| Model | Algorithm | Robustness | Consistency |
| --- | --- | --- | --- |
| Bipartite graphs | Randomized LA-B | $1/(1-e^{-\lambda})$ | $\lambda/(1-e^{-\lambda})$ |
| General graphs | Deterministic LA-G | $1+1/\lambda$ | $1+\lambda$ |

The paper proves optimal tradeoffs for randomized algorithms in the bipartite setting and deterministic algorithms in the general setting. Experiments compare $\lambda\in\{0.25,0.50,0.75\}$ against Blind-Following, PDLA, Primal-Dual and, for bipartite graphs, GreedyAllocation. Curves are compared at the same lambda values.

---

## Repository Structure

```text
.
├── main.py                      # Instances, exact benchmarks, advice, algorithms and plots
├── heavy_tail.py                # Weight sampling, certificates and the earlier pilot
├── heavy_tail_parallel.py       # Complete protocol matched to the original uniform experiments
├── plot_heavy_tail.py           # Supplementary figure from released summary data
├── test_heavy_tail.py           # Solver, distribution and pilot checks
├── test_parallel_weights.py     # Exact protocol matching and uniform-result regression checks
├── paper/                      # Extended manuscript, LaTeX source and figure dependencies
├── requirements.txt             # Versions used to validate this release
├── data/oregon1/                 # Nine original Oregon-1 .txt.gz snapshots
├── results/
│   ├── raw_results.csv          # Per-instance costs and competitive ratios
│   ├── summary_results.csv      # Aggregated log10 ratios, standard deviations and counts
│   ├── er_bipartite.pdf/png/svg
│   ├── er_general.pdf/png/svg
│   ├── real_bipartite.pdf/png/svg
│   ├── real_general.pdf/png/svg
│   ├── real_models.pdf/png/svg   # Combined real-data figure used in the paper
│   ├── heavy_tail/             # Earlier exploratory experiment
│   └── heavy_tail_parallel/    # Complete matched synthetic and Oregon-1 experiments
├── .gitignore
└── README.md
```

`main.py` is self-contained and does not import project-local modules.

---

## Quick Start

### 1. Environment Setup

Validated with Python 3.9 and the package versions in `requirements.txt`:

```bash
git clone https://github.com/RealInsistWu/Learning-Augmented-Online-Vertex-Cover.git
cd Learning-Augmented-Online-Vertex-Cover
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Publication plotting requires the Helvetica font family. Mathematical notation uses Matplotlib's Computer Modern MathText fonts. The Agg backend runs without a display server, and plotting does not require an external TeX installation.

### 2. Recreate Figures from Released Results

The experiment results and datasets are already included. Recreate all figures without rerunning the experiments:

```bash
python main.py --plot-only --out-dir results
```

The paper uses `er_bipartite.pdf`, `er_general.pdf` and `real_models.pdf`. The two separate real-data views are also exported. Each figure is saved as PDF, SVG and a 500 dpi PNG preview.

![Synthetic bipartite results](results/er_bipartite.png)

![Synthetic general-graph results](results/er_general.png)

![Oregon-1 results](results/real_models.png)

### 3. Run a Small Synthetic Experiment

```bash
python main.py --n 10 --synthetic-trials 1 --real-trials 0 \
  --er-ps 0.1 --replacement-rates 0,0.5,1 --lambdas 0.5 \
  --no-download --out-dir results/smoke
```

### 4. Run the Paper Configuration

```bash
python main.py --n 500 --synthetic-trials 100 --real-trials 100 \
  --er-ps 0.1,0.2,0.5 --lambdas 0.25,0.5,0.75 \
  --no-download --out-dir results/paper
```

`--n` specifies the number of vertices on each side, so the synthetic default has 500 offline and 500 online vertices. The real experiments use all nine included snapshots. Bipartite offline optima use the weighted minimum-cut reduction; general-graph optima use SciPy's mixed-integer vertex-cover formulation. Full runs solve many exact optimization problems and take substantially longer than the small example.

See all options with:

```bash
python main.py --help
```

---

## Reproducibility

| Released resource | Contents |
| --- | --- |
| `data/oregon1/` | Nine compressed, unmodified Oregon-1 graph snapshots |
| `results/raw_results.csv` | 224,400 per-instance algorithm results |
| `results/summary_results.csv` | 748 aggregated configurations across four experiment groups |
| `results/*.pdf`, `results/*.png`, `results/*.svg` | Separate and combined experiment figures |

The logarithmic average competitive ratio is the mean of `log10(cost / opt_cost)`. Shaded regions show one standard deviation in the same logarithmic scale. Synthetic configurations aggregate 100 trials; real-data configurations pool 100 trials for each of the nine snapshots. The recorded CSV files and original graph snapshots are unchanged from the supplied experiment release.

Publication formatting preserves the original plotted means, uncertainty ranges and uncertainty-fill colors/transparency. Labels use regular Helvetica, with at least 9 pt main labels at the manuscript text width. Foreground colors use darker shades of the original hues to maintain contrast on shaded backgrounds. Method line families are retained, with additional dash-spacing distinctions for grayscale reading. Stroked lines are at least 0.5 pt at manuscript width. PDF text is drawn as vector outlines to avoid Type 3 and CID/Identity-H fonts.

New runs under `results/smoke/` and `results/paper/` are ignored by Git. Running `--plot-only` only reads the summary CSV and rewrites the figures.

### Heavy-Tailed Vertex Weights

The completed matched release contains **7,200 weighted instances and 673,200 algorithm records**. Every offline optimum is certified. All 224,400 original uniform costs are unchanged, and the regenerated uniform PNG figures are pixel-identical to the original publication figures.

The extended manuscript repeats **all four groups of the uniform-weight experiments**, changing the vertex-weight distribution to untruncated Pareto weights with shape $\alpha\in\{1.5,2.5\}$ and scale $(\alpha-1)/(2\alpha)$. The uniform and Pareto distributions all have population mean $1/2$. Each Pareto weight uses the same uniform quantile as its control: $W=s_\alpha(1-U)^{-1/\alpha}$.

| Setting | Uniform and each Pareto distribution |
| --- | --- |
| Synthetic graphs | 500 offline + 500 online vertices; $p\in\{0.1,0.2,0.5\}$; 100 trials per setting |
| Real graphs | All nine Oregon-1 snapshots; 100 trials per snapshot under each graph model |
| Advice corruption | Original replacement-rate grid $0,0.1,\ldots,1$, with the original floating-point values used as RNG keys |
| Tradeoff parameters | $\lambda\in\{0.25,0.5,0.75\}$ |
| Paired inputs | Same graph, offline/online partition, arrival order, weight quantiles, advice-flip masks and algorithm random seeds |
| Algorithms | Same functions and seed keys as `main.add_rows` |
| Statistic | LACR = mean log10(ALG/OPT); one sample standard deviation |
| Plotting | `main.plots`, including the original LACR label, axes, ticks, fonts, colors, line styles, legends, shading and export sizes |

| Weight distribution | Synthetic bipartite | Synthetic general | Oregon-1 (both models) |
| --- | --- | --- | --- |
| Uniform | [Figure](results/heavy_tail_parallel/uniform/er_bipartite.pdf) | [Figure](results/heavy_tail_parallel/uniform/er_general.pdf) | [Figure](results/heavy_tail_parallel/uniform/real_models.pdf) |
| Pareto, shape 1.5 | [Figure](results/heavy_tail_parallel/pareto_1.5/er_bipartite.pdf) | [Figure](results/heavy_tail_parallel/pareto_1.5/er_general.pdf) | [Figure](results/heavy_tail_parallel/pareto_1.5/real_models.pdf) |
| Pareto, shape 2.5 | [Figure](results/heavy_tail_parallel/pareto_2.5/er_bipartite.pdf) | [Figure](results/heavy_tail_parallel/pareto_2.5/er_general.pdf) | [Figure](results/heavy_tail_parallel/pareto_2.5/real_models.pdf) |

Synthetic curves aggregate 100 trials. Each real-data curve pools 100 trials for each of the nine snapshots, giving 900 observations per point, exactly as in the uniform-weight figures. The synthetic general-graph view uses the original displayed range $[0,0.3]$; all CSVs retain the complete replacement-rate range $[0,1]$.

```bash
# Reproduce all matched controls and heavy-tailed experiments.
python heavy_tail_parallel.py --n 500 --er-ps 0.1,0.2,0.5 \
  --synthetic-trials 100 --real-trials 100 --lambdas 0.25,0.5,0.75 \
  --seed 42 --workers 4 --max-seconds 10800 \
  --out-dir results/heavy_tail_parallel_unlimited

# Recreate the figures from the released summaries.
python heavy_tail_parallel.py --plot-only --out-dir results/heavy_tail_parallel

python -m unittest -v test_heavy_tail.py test_parallel_weights.py
```

`results/heavy_tail_parallel/` contains one subdirectory per weight distribution (`uniform`, `pareto_1.5`, `pareto_2.5`). Each subdirectory supplies `raw_results.csv.gz`, `summary_results.csv`, `instances.csv.gz`, and the same five PDF/PNG/SVG views generated by the original plotting function. Python and Pandas read the compressed CSVs directly. The original uniform algorithm costs are reused verbatim from `results/raw_results.csv`; every uniform offline optimum and advice/RNG sequence is independently reconstructed and checked against that release. The Pareto runs call `main.add_rows` with the corresponding paired inputs.

The supplementary driver uses POSIX worker alarms and was validated on macOS; the exact software versions are recorded in `environment.json`.

The raw data include ADVICE, ALG/ADVICE and ADVICE/OPT alongside the original cost and competitive-ratio fields. ADVICE is the full advice-induced feasible cover. The original Blind-Following implementation acts when an arrival reveals edges, and therefore can omit isolated vertices even if their advice bit is 1; the same implementation is used under all three weight distributions.

Bipartite optima use exact integer-capacity cuts. General-graph optima use HiGHS with a zero relative-gap target, one solver thread per worker and no per-solve time limit by default. The released runs used a 600-second limit, but every solve completed with zero gap in under 55 seconds, so the limit never took effect. Their original configuration and certificates are retained; the command above writes new runs to a separate directory. An uncertified solve stops the experiment, preserving completed caches for resumption. No graph or trial is skipped. Instance certificates include the optimal cover, solver status, relative gap, graph/arrival-order hash and weight hash. Configuration, software versions, source-data hashes and code hashes are recorded alongside the results.

The water-level constraint is evaluated by its equivalent piecewise-linear root, with the original bisection as a numerical fallback. PDLA compares against the minimum of its pre-sampled thresholds, which is equivalent to testing whether any threshold was crossed. These changes preserve the random draws and selection rules; regression checks reproduce the released uniform costs in all four experiment groups.

The earlier 600-instance exploratory experiment remains in `results/heavy_tail/` for provenance. The manuscript now uses the complete matched protocol in `results/heavy_tail_parallel/`.

### Dataset Source

The graph snapshots are from the [SNAP Oregon-1 dataset](https://snap.stanford.edu/data/oregon1.html), containing Autonomous Systems peering graphs inferred from Oregon Route Views between March 31 and May 26, 2001. Please credit the dataset source and its associated work:

Jure Leskovec, Jon Kleinberg and Christos Faloutsos. *Graphs over Time: Densification Laws, Shrinking Diameters and Possible Explanations*. KDD, 2005.

---

## Citation

```bibtex
@misc{lu2026learningaugmentedonlinevertexcover,
  title         = {Learning-Augmented Algorithms for Online Vertex Cover},
  author        = {Tianhang Lu and Runtian Ren and Shengcai Liu},
  year          = {2026},
  eprint        = {2606.22831},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CC},
  url           = {https://arxiv.org/abs/2606.22831}
}
```

## Acknowledgments

This work was supported by the Natural Science Foundation of China under Grant 62502192 and Grant 92682123.

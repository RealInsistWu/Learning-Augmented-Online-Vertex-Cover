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
├── heavy_tail.py                # Paired uniform/Pareto weight experiments
├── plot_heavy_tail.py           # Supplementary figure from released summary data
├── test_heavy_tail.py           # Solver, distribution and protocol checks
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
│   └── heavy_tail/             # Paired experiment data, certificates and supplementary figure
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

The extended manuscript compares Uniform(0,1) with untruncated Pareto weights of shape $\alpha\in\{1.5,2.5\}$ and scale $(\alpha-1)/(2\alpha)$. All three distributions have population mean $1/2$; the Pareto distributions have survival function $\Pr[W>w]=(s/w)^\alpha$ for $w\geq s$. The shape-1.5 distribution has infinite population variance.

Each graph model uses 100 independent trials with 500 offline and 500 online vertices, edge probability 0.1, and a random online arrival order. Within each trial, the three distributions share the graph, arrival order, weight quantiles, advice corruption masks and algorithm random seeds. The replacement rates are 0, 0.05, 0.1, 0.25, 0.5, 0.75 and 1. The algorithms and $\lambda\in\{0.25,0.5,0.75\}$ match the main experiments. Equal numerical lambda values are an empirical comparison, rather than a calibration to equal theoretical tradeoffs.

```bash
# Regenerate the supplementary figure without rerunning the experiments.
python heavy_tail.py --plot-only --out-dir results/heavy_tail

# Reproduce the 600-instance experiment (completed instances are cached).
python heavy_tail.py --n 500 --p 0.1 --trials 100 \
  --models bipartite,general --replacement-rates 0,.05,.1,.25,.5,.75,1 \
  --lambdas .25,.5,.75 --seed 42 --mip-time-limit 600 \
  --max-seconds 7200 --out-dir results/heavy_tail

python -m unittest -v test_heavy_tail.py
```

`results/heavy_tail/raw_results.csv` records costs, OPT, ADVICE, ALG/OPT, ALG/ADVICE and ADVICE/OPT. `summary_results.csv` gives means and sample standard deviations of log10(ALG/OPT), with arithmetic and advice-relative summaries. `instances.csv` records the optimal cover, solver status, relative gap, graph/arrival-order and weight hashes, and weight diagnostics for each instance. Configuration, code hashes, software versions and run counts are recorded in the adjacent JSON files. The figure uses one sample standard deviation, rather than a confidence interval.

Bipartite OPT uses a minimum cut with exact integer capacities obtained from the binary-rational representation of the input weights. This avoids floating residual arcs that can otherwise produce an incorrect cut partition. General-graph OPT uses HiGHS with a zero relative-gap target and a 600-second safety limit per instance. An uncertified solve stops the run; instances are never skipped. Cached instances are reused only with matching code and configuration hashes. The supplementary Blind-Following cost is exactly ADVICE, including any isolated vertex recommended by advice bit 1.

The initial 60-second solver limit was increased to 600 seconds after one instance timed out without an optimality certificate. The 593 already-certified instances were retained, and all seven remaining instances were kept. `initial_config.json` and `configuration_amendment.json` record this resource-only change; graphs, weights, advice and online algorithms were unchanged.

The original released experiment CSV files and figures are retained separately. All 1,200 original bipartite offline optima were independently recomputed with exact integer-capacity cuts and matched the released values (`existing_optima_audit.json`). The additional results use the corrected minimum-cut implementation; the online algorithms are unchanged. The supplementary PDF and SVG retain editable text and embedded fonts.

The completed run contains 600 certified instances and 35,700 algorithm records. On both Pareto distributions, LA-B and LA-G have lower mean LACR than PDLA at each tested lambda and replacement rate. This does not imply uniform superiority over all baselines: Blind-Following is optimal at replacement rate zero, and Primal-Dual can outperform LA-G at high replacement rates.

![Paired uniform and heavy-tailed weight experiments](results/heavy_tail/heavy_tail.png)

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

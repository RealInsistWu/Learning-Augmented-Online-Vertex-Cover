# Extended manuscript

`arxiv.pdf` contains the updated extended manuscript. The four proofs previously deferred from the camera version appear after their corresponding statements. The Experiments section repeats the complete synthetic and Oregon-1 protocol with Pareto weights. Graphs, partitions, arrivals, advice-flip masks, algorithm seeds, parameter grids, trial counts and plotting functions match the original uniform-weight experiments.

The matched data and figures are in `../results/heavy_tail_parallel/`. The original uniform costs are retained, and their offline optima and advice sequences are independently reconstructed and checked. Every synthetic point uses 100 trials; every real-data point pools 900 observations over nine snapshots.

Compile with the supplied template and figure dependencies:

```bash
pdflatex arxiv.tex
bibtex arxiv
pdflatex arxiv.tex
pdflatex arxiv.tex
```

The included `.bbl` also permits compilation without rerunning BibTeX. Rerun LaTeX if it requests another pass for cross-references.

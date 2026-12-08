# Extended manuscript

`arxiv.pdf` is the updated extended manuscript. The four proofs previously deferred from the camera version appear after their corresponding statements. Appendix A reports the additional heavy-tailed vertex-weight experiments, using the data in `../results/heavy_tail/`.

Compile the supplied source with a LaTeX installation containing the standard packages used by the AAAI template:

```bash
pdflatex arxiv.tex
bibtex arxiv
pdflatex arxiv.tex
pdflatex arxiv.tex
```

The included `.bbl` also permits compilation without rerunning BibTeX. This directory supplies every figure and local template dependency needed by `arxiv.tex`.

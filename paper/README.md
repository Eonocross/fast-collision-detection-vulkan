# Paper Draft â€” ACM SIGGRAPH / TOG (`acmart`, `acmtog`)

**Title:** *Spatio-Temporal Neighbor Caching for Dynamic Proximity Queries*

This directory contains the collaborative LaTeX manuscript in official ACM SIGGRAPH / TOG (`acmtog`) format. Contributors can edit individual sections under `sections/`, add citations to `references.bib`, or drop figures into `figures/` via normal pull requests.

## Building Locally

**Recommended (zero TeX Live install, auto-downloads `acmart`):**
```bash
brew install tectonic   # macOS (or cargo install tectonic / conda)
cd paper && make
```

**With TeX Live (`latexmk`):**
```bash
cd paper && latexmk -pdf main.tex
```

Every PR touching `paper/` also automatically compiles `main.pdf` in GitHub Actions (`.github/workflows/paper.yml`) and uploads it as a downloadable artifact.

## Structure
- `main.tex` â€” ACM `acmtog` preamble, title, teaser figure, section includes
- `references.bib` â€” BibTeX bibliography (see [#96](https://github.com/LuckyIYI/fast-collision-detection/issues/96))
- `sections/00_abstract.tex` through `sections/07_limitations_conclusion.tex` â€” modular paper sections
- `figures/` â€” rendered figures (`st_knn_fig1.png`, `wing_lemma_fig2.png`)

## Rigid-deformable recall figure

`figures/rigid_deformable_recall.pdf` is a vector plot of the global and independently
ranked cross-body critical Top-4 targets from `bench/rigid_deformable/results`.
It uses the recorded BVH8 K=4 sphere case at n=24, including both body orders and
frame zero. It is not a new kernel timing result or a closed-loop simulation.

From the repository root, with Python and Matplotlib (validated with 3.11.2):

```sh
python paper/figures/plot_rigid_deformable.py
```

The generator checks the selected 288 observations for completeness, recomputes
every plotted numerator and denominator from the compressed raw CSV, and compares
them with the published summary. It also checks that exhaustive cross-body contact
counts are unchanged by body reversal. Outputs are the vector PDF, a PNG preview,
and a JSON audit with source hashes and the exact counts. Rebuild the paper after
regeneration; changing the data does not automatically update the prose.

## Coordination Issues
- **RFC 1 (Closed-Loop Sims, Ablations & Baselines):** [#114](https://github.com/LuckyIYI/fast-collision-detection/issues/114)
- **RFC 2 (Non-Cloth Generalization & Limitations):** [#115](https://github.com/LuckyIYI/fast-collision-detection/issues/115)
- **RFC 3 (Venue, Authorship Metadata & Section Owners):** [#116](https://github.com/LuckyIYI/fast-collision-detection/issues/116)

# Monarchy vs Democracy: A Cross-National Study

A reproducible research pipeline that studies how a country's **governing system**
relates to **democracy**, **freedom**, and **quality of life**. It retrieves real
per-country data from public sources, classifies every country in a fine-grained
regime typology, runs statistical and machine-learning analysis, produces figures,
and compiles a LaTeX research paper with `pdflatex`.

## What it measures

For every country with available data we collect:

- **Governing system** (fine-grained tree: absolute / constitutional monarchy,
  presidential / semi-presidential / parliamentary republic, one-party state,
  theocracy, and so on)
- **EIU Democracy Index** (overall score and five sub-indices)
- **Freedom House** scores (political rights, civil liberties, status)
- **GDP per capita (PPP)** and **life expectancy** (World Bank)
- **Human Development Index** (UNDP)
- **World Happiness Report** ladder score

## Project layout

```
src/monarchy_democracy/   core package (sources, classify, merge, analysis, viz)
scripts/                  numbered pipeline entry points (01..04)
data/raw/                 normalized source CSVs
data/processed/           merged master dataset
figures/                  generated figures used by the paper
results/                  analysis result tables (CSV/JSON)
paper/                    paper.tex, refs.bib, compiled PDF
tests/                    unit tests for classify and merge
```

## Setup

```bash
uv sync --extra dev
```

## Run the pipeline

```bash
uv run python scripts/01_fetch.py      # build/refresh raw source data
uv run python scripts/02_merge.py      # reconcile to ISO3 and merge
uv run python scripts/03_analyze.py    # statistics + ML, writes results/
uv run python scripts/04_figures.py    # writes figures/
```

## Build the paper

```bash
cd paper
pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```

Turkish version:

```bash
pdflatex paper_tr.tex && bibtex paper_tr && pdflatex paper_tr.tex && pdflatex paper_tr.tex
```

Or run the helper build script (builds both English and Turkish PDFs):

```bash
uv run python scripts/build_paper.py
```

## Data sources

Economic and health indicators are pulled live from the World Bank API. The
governance typology and the published indices (Democracy Index, Freedom House,
HDI, World Happiness Report) are assembled from public reference tables and stored
under `data/raw/` for full reproducibility.

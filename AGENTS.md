# LLM agent instructions

## Project shape

See [README.md](README.md) for the full overview and package lists.

- This repo holds the lesson files for *Machine Learning for Psychologists* (ML
  in R and Python, based on *An Introduction to Statistical Learning*). It is a
  collection of teaching scripts, not an R package or app.
- Lessons live in numbered folders (`01 intro with regression/`, `02 cross
  validation/`, ... `08 clustering/`). Each has R scripts (`.R`) and, where
  available, matching Python scripts (`.py`).
- R and Python versions of a lesson should mirror each other as closely as
  possible (same examples, same flow, same section headings).
- Scripts are written for students: keep them readable and heavily commented
  (explain *why*). Some code intentionally does not work, to teach debugging -
  do not "fix" it unless asked.
- `README.qmd` renders to `README.md`; edit the `.qmd` and not the `.md`. The
  package tables are generated from the scripts, so keep `library()` / `import`
  statements at the top of scripts (or where first needed).
- Python environment is managed with **uv** (Python 3.13, pinned in
  `.python-version`). Dependencies live in [pyproject.toml](pyproject.toml)
  (locked in `uv.lock`). Use `uv add <pkg>` / `uv remove <pkg>` / `uv sync` /
  `uv run <script>`, and do not use `pip install`. When a script imports a new
  module, add it with `uv add`. `pandas` is kept at `<3` because `dalex`
  requires it.
- See [TODO.md](TODO.md) for planned work (e.g. missing Python lessons).

## R

- Use **tidymodels** for modeling and **tidyverse** for data wrangling and
  plotting (ggplot2). See the [tidymodels](.agents/skills/tidymodels/SKILL.md)
  skill.
- Follow modern tidyverse style (native pipe, `join_by()`, `.by`, etc.) - see
  the [writing-tidyverse-r](.agents/skills/writing-tidyverse-r/SKILL.md) skill.
- For slow code, profiling, or parallelism see
  [optimizing-r](.agents/skills/optimizing-r/SKILL.md).
- Post-model analysis: {easystats} where useful; {marginaleffects} /
  {DALEX} for explanations (as used in lesson 07).

## Python

- **scikit-learn** for everything modeling-related: splitting, models,
  pipelines, cross-validation, tuning, metrics - see the
  [scikit-learn](.agents/skills/scikit-learn/SKILL.md) skill.
- **mlfeatures** (`Recipe`, `Step*`, `Selectors as s`, `RecipeTransformer`) for
  all preprocessing, instead of sklearn's `ColumnTransformer` / preprocessing
  classes. Wrap the recipe with `RecipeTransformer` to put it in a sklearn
  `Pipeline`.  See the [mlfeatures](.agents/skills/mlfeatures/SKILL.md) skill
- **polars** over pandas for data handling - see the
  [polars](.agents/skills/polars/SKILL.md) skill. Use pandas only when a library
  requires it (e.g. `ISLP.load_data`, `patsy`, `statsmodels`); convert with
  `pl.DataFrame(...)` as early as possible. The
  [pandas](.agents/skills/pandas/SKILL.md) skill is for those unavoidable cases.
- **plotnine** for visualization (ggplot2 grammar, mirrors the R scripts). Avoid
  matplotlib/seaborn unless plotnine cannot do the job.
- When porting R scripts to Python (or vice versa), see
  [r-to-python-translator](.agents/skills/r-to-python-translator/SKILL.md).
- Scripts use top-level statements: wrap anything you want to see in
  `print(...)` rather than relying on bare expressions.

## Conventions

- Do not modify raw/source data; datasets come from `ISLR`/`ISLP` and other
  packages.
- Set seeds (`set.seed()`, `random_state=`) wherever randomness is involved so
  results are reproducible.
- Keep changes minimal and consistent with the surrounding lesson's style.

## Skills

Available in [.agents/skills](.agents/skills):

| Skill | Use for |
|:---|:---|
| [metaprogramming-rlang](.agents/skills/metaprogramming-rlang/SKILL.md) | Tidy evaluation, programmatic tidyverse |
| [optimizing-r](.agents/skills/optimizing-r/SKILL.md) | Profiling, benchmarking, parallel R |
| [writing-tidyverse-r](.agents/skills/writing-tidyverse-r/SKILL.md) | Tidyverse style and patterns in R |
| [tidymodels](.agents/skills/tidymodels/SKILL.md) | Modeling in R |
| [r-to-python-translator](.agents/skills/r-to-python-translator/SKILL.md) | Translating R scripts to Python |
| [scikit-learn](.agents/skills/scikit-learn/SKILL.md) | ML models, pipelines, evaluation in Python |
| [polars](.agents/skills/polars/SKILL.md) | Data handling in Python (preferred) |
| [pandas](.agents/skills/pandas/SKILL.md) | Only where pandas is unavoidable |
| [mlfeatures](.agents/skills/mlfeatures/SKILL.md) | Feature engineering and preprocessing in Python |

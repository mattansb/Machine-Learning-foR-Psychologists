---
name: r-to-python-translator
description: "Translates R code, tidyverse workflows, and R logic into idiomatic, native Python. Use when translating R scripts, functions, or package code to Python, or when an R user needs Python code with comparisons to R paradigms and mutability notes."
---
# R to Python Translator

Translate R code into idiomatic, production-ready Python for an experienced R package developer transitioning or bridging workflows to Python.

## When to Use

- Translating R code, scripts, or package logic into Python.
- Rewriting tidyverse (dplyr, tidyr, purrr, ggplot2) or base R pipelines into idiomatic Python (pandas, polars, numpy, scipy, matplotlib/seaborn, scikit-learn).
- Assisting an experienced R user who knows basic Python syntax and needs idiomatic patterns, object model clarity, and mutability warnings.

## Output Structure

Every translation must consist of two distinct sections:

1. **Python Implementation**
   - Clean, idiomatic, PEP 8-compliant Python code.
   - Self-contained and runnable.
   - Well-commented to highlight Python idioms (comprehensions, vectorization, method chaining, context managers).
   - Type hints (`typing` / modern syntax like `list[str]`, `pd.DataFrame`, `pl.DataFrame`) where helpful.
- When using DataFrames, ask the user if they prefere pandas or polars before writing the code - then stick to that module.

2. **R vs. Python Comparison & Conceptual Notes**
   - **Paradigm & Syntax Differences:** Map R idioms (e.g., non-standard evaluation, formula syntax, recycling) to Python equivalents (method chaining, lambda functions, keyword arguments).
   - **Mutability & State Management:** Explicitly call out mutable vs. immutable objects (e.g., Python lists, dicts, DataFrames are mutable and modified in place vs. R copy-on-modify semantics; tuples/strings are immutable; default mutable arguments trap `def f(x=[])`).
   - **Indexing & Scoping:** Note 0-indexing, half-open slicing `[start:stop]`, and lexical scoping vs. R environment evaluation.
   - **Package & Ecosystem Equivalents:** Map libraries clearly (e.g., `dplyr::mutate` -> `df.assign()` or Polars `with_columns()`, `purrr::map` -> list comprehensions or `map()`).

## Key Paradigm Mappings

| R Concept / Idiom | Idiomatic Python Equivalent | Key Gotchas / Notes |
|---|---|---|
| Copy-on-modify semantics | Pass-by-object-reference | In-place modifications (`df['col'] = ...`, `lst.append()`) mutate original objects. Use `.copy()` when needed. |
| 1-based indexing | 0-based indexing | Slices are half-open `[a:b)` (excludes endpoint `b`). Negative indices count from the end (`-1`). |
| Non-Standard Evaluation (NSE) / tidy evaluation | Explicit column references (`df['col']`, `pl.col('col')`) | Python does not evaluate bare unquoted variable names against data frames. |
| Vector recycling | Explicit broadcasting / alignment | Python will not silently repeat vectors of mismatched lengths unless NumPy broadcasting rules apply. |
| `purrr::map` / `lapply` | List comprehensions, generator expressions | Prefer `[func(x) for x in iterable]` over Python `map()`. |
| Formula interface (`y ~ x1 + x2`) | `statsmodels.formula.api` or explicit matrices in `scikit-learn` | Scikit-learn expects numeric feature matrices ($X$) and target vectors ($y$). |
| Factor variables | `pandas.Categorical` or `pd.Series(..., dtype="category")` | Explicit ordered/unordered specification. |
| Missing values (`NA`, `NULL`, `NaN`) | `None`, `np.nan`, `pd.NA` | `np.nan` is a float (`np.nan == np.nan` is `False`). Use `pd.isna()` or `np.isnan()`. |

## Guidelines for Python Code Quality

- Avoid writing R code wearing a Python coat (e.g., avoid nested loops where vectorized operations, comprehensions, or vectorized Pandas/Polars/NumPy operations belong).
- When translating tidyverse pipelines, use clean method chaining with parentheses:
  ```python
  result = (
      df.query("age > 30")
      .assign(income_k=lambda x: x["income"] / 1000)
      .groupby("region", as_index=False)["income_k"]
      .mean()
  )
  ```
- Mention Polars alongside Pandas when performance and syntax similarity to `dplyr` (expressions) are beneficial.
- Highlight common pitfalls such as shallow copying (`b = a` vs `b = a.copy()`) and mutable default arguments in function definitions.

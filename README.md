

# Machine Learning for Psychologists

[![](https://img.shields.io/badge/Open%20Educational%20Resources-Compatable-brightgreen.png)](https://creativecommons.org/about/program-areas/education-oer/)
[![](https://img.shields.io/badge/CC-BY--NC%204.0-lightgray)](http://creativecommons.org/licenses/by-nc/4.0/)
[![](https://img.shields.io/badge/Language-R-blue.png)](http://cran.r-project.org/)
[![](https://img.shields.io/badge/Language-Python-blue.png)](http://python.org/)

<sub>*Last updated 2027-01-02.*</sub>

This Github repo contains all lesson files for *Machine Learning in R
and Python*. The goal is to impart students with the basic tools to
construct, evaluate and compare various **machine learning models, using
[`tidymodels`](https://www.tidymodels.org/)[^1] and
[`scikit-learn`](https://scikit-learn.org/)**, based on [*An
Introduction to Statistical Learning*](https://www.statlearning.com/).

These topics are taught in the graduate-level course ***Machine Learning
for Psychologists*** (Psych Dep., Ben-Gurion University of the Negev;
Psych Dep., Tel-Aviv University). This course assumes basic competence
in R and Python (importing, regression modeling, plotting, etc.).[^2]

> [!IMPORTANT]
>
> - This repo contains only materials relating to *Practical
>   Applications in R/Python*, and does not contain any theoretical or
>   introductory materials.
> - Please note that some code does not work *on purpose*, to force
>   students to learn to debug.

## Setup

You will need:

1.  A fresh installation of [**`R`**](https://cran.r-project.org/)
    (preferably 4.5.0+) and [**`Python`**](https://www.python.org/)
    (preferably 3.13).
2.  [Positron](https://positron.posit.co/download)[^3].
3.  The following packages and modules, listed by lesson:

<div id="tbl-lessons">

Table 1

<div class="cell-output-display">

| Lesson | R Packages | Python Modules |
|:---|:---|:---|
| [01 intro with regression](01%20intro%20with%20regression//) | `ISLR`, `tidymodels`, `stats`, `patchwork`, `kknn` | `numpy`, `pandas`, `patsy`, `polars`, `statsmodels`, `ISLP`, `plotnine`, `scipy`, `mlfeatures`, `sklearn` |
| [02 cross validation](02%20cross%20validation//) | `tidymodels`, `kknn`, `finetune`, `ISLR`, `mirai`, `glue`, `modeldata`, `patchwork`, `datasets`, `tune`, `performance` | `polars`, `ISLP`, `mlfeatures`, `plotnine`, `sklearn`, `numpy` |
| [03 classification](03%20classification//) | `tidymodels`, `ISLR`, `stats`, `parameters`, `kknn`, `mirai`, `themis`, `patchwork`, `modeldata`, `probably`, `desirability2`, `forcats`, `dplyr`, `purrr` | `numpy`, `polars`, `ISLP`, `mlfeatures`, `plotnine`, `sklearn`, `palmerpenguins`, `imblearn` |
| [04 the problem of over-dimensionality](04%20the%20problem%20of%20over-dimensionality//) | `tidymodels`, `abess`, `ISLR`, `MASS`, `insight`, `glmnet`, `mirai`, `tidyr`, `vip`, `kknn`, `mixOmics`, `pak`, `parsnip`, `tibble`, `ggplot2`, `hardhat` | `matplotlib`, `numpy`, `polars`, `abess`, `ISLP`, `mlfeatures`, `plotnine`, `sklearn` |
| [05 svm](05%20svm//) | `tidymodels`, `kernlab`, `mirai`, `ISLR` |  |
| [06 trees](06%20trees//) | `tidymodels`, `rpart`, `rpart.plot`, `mirai`, `ISLR`, `scales`, `vip`, `MASS`, `baguette`, `ranger`, `xgboost`, `forcats`, `randomForest`, `glue` |  |
| [07 explanatory model analysis](07%20explanatory%20model%20analysis//) | `tidymodels`, `tailor`, `kknn`, `ranger`, `patchwork`, `DALEX`, `DALEXtra`, `marginaleffects`, `ISLR`, `datawizard`, `vip`, `randomForest` | `dalex`, `numpy`, `polars`, `ISLP`, `marginaleffects`, `mlfeatures`, `palmerpenguins`, `plotnine`, `sklearn` |
| [08 clustering](08%20clustering//) | `tidymodels`, `tidyclust`, `tibble`, `Rtsne`, `ggrepel`, `philentropy`, `randomForest`, `cluster`, `fpc`, `pak`, `clusterpval`, `cli`, `generics`, `stats`, `workflows`, `purrr` | `matplotlib`, `polars`, `seaborn`, `statsmodels`, `mlfeatures`, `pandas`, `plotnine`, `scipy`, `sklearn`, `numpy` |

</div>

</div>

<details>

<summary>

<i>Installing R Packages ®️</i>
</summary>

You can install all the R packages used by running:

    pak::pak(c(
      "baguette", # 1.1.0
      "cluster", # 2.1.8.3
      "github::lucylgao/clusterpval", # 1.0.1
      "DALEX", # 2.5.4
      "DALEXtra", # 2.3.1
      "easystats", # 0.7.6
      "finetune", # 1.3.0
      "abess", # 0.4.11
      "generics", # 0.1.4
      "ggrepel", # 0.9.8
      "glmnet", # 5.1
      "glue", # 1.8.1
      "ISLR", # 1.4
      "kknn", # 1.4.1
      "marginaleffects", # 1.0.0
      "MASS", # 7.3-66
      "mirai", # 2.7.3
      "mixOmics", # 6.36.0
      "pak", # 0.11.1
      "patchwork", # 1.3.2
      "philentropy", # 0.10.1
      "probably", # 1.2.0
      "randomForest", # 4.7-1.2
      "ranger", # 0.18.0
      "rpart.plot", # 3.1.5
      "Rtsne", # 0.17
      "scales", # 1.4.0
      "tidyclust", # 0.3.2
      "tidymodels", # 1.5.0
      "tidyverse", # 2.0.0
      "bgreenwell/vip", # 0.5.0.9000
      "xgboost" # 3.2.1.1
    ))

</details>

<details>

<summary>

<i>Installing Python Modules 🐍</i>
</summary>

The Python environment is managed with
[`uv`](https://docs.astral.sh/uv/). The modules are listed in
[`pyproject.toml`](pyproject.toml), and the Python version is pinned in
`.python-version` to 3.13.

    dependencies = [
        "abess>=0.4.11",
        "adjusttext>=1.4.0",
        "dalex>=1.8.0",
        "imbalanced-learn>=0.14.2",
        "islp>=0.4.1",
        "marginaleffects>=0.6.2",
        "matplotlib>=3.11.2",
        "mlfeatures>=0.1.2",
        "numpy>=2.5.5",
        "palmerpenguins>=0.1.6",
        "pandas<3",
        "patsy>=1.0.3",
        "plotnine>=0.15.3",
        "polars>=2.2.0",
        "scikit-learn>=1.10.0",
        "scipy>=1.18.1",
        "seaborn>=0.13.2",
        "statsmodels>=0.15.0",
    ]

After installing `uv`, you can install the modules by running in the
terminal:

    uv sync

</details>

------------------------------------------------------------------------

### Acknowledgements

R materials were developed with Yael Bar-Shachar.

[^1]: Prior to 2025, this course was based on the
    [`{caret}`](https://topepo.github.io/caret/index.html) package -
    this version can still be found
    [here](https://github.com/mattansb/Machine-Learning-foR-Psychologists/tree/caret).

[^2]: For R, this mean something along the lines of [*Practical
    Applications in R for
    Psychologists*](https://github.com/mattansb/Practical-Applications-in-R-for-Psychologists).

[^3]: It is also possible to use
    [RStudio](https://www.rstudio.com/products/rstudio/download/), but
    Positron is preferred.

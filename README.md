# Bayesian Analysis of Premier League Managerial Impact

This project tests the “new manager bounce”: whether Premier League teams improve during a manager’s first ten league matches.

Using 7,600 team-match observations from the 2014/15 through 2023/24 seasons, I fitted hierarchical Bayesian Poisson and negative-binomial models in R and Stan. The models estimate changes in goals scored and conceded while accounting for home advantage and variation across teams, opponents, and seasons.

## Approach

Managerial tenure was divided into:

- Matches 1–3
- Matches 4–6
- Matches 7–10
- Established tenure: match 11 onward

The workflow includes data validation, prior and posterior predictive checks, convergence diagnostics, credible intervals, posterior probabilities, and comparison of Poisson and negative-binomial specifications.

## Findings

The results do not support a consistent immediate “new manager bounce.” Under the hierarchical negative-binomial specification:

- Goals scored during matches 1–3 were estimated to be 2.2% lower than during established tenures, but the 95% credible interval included no difference.
- Goals scored were approximately 5.1% lower during matches 4–6 and 8.0% lower during matches 7–10.
- Goals conceded were approximately 11.0% higher during matches 7–10 (95% credible interval: 2.8%–19.4% higher).

The estimates suggest that performance was broadly unchanged immediately after an appointment and deteriorated later in the ten-match window. These are observational associations, not causal effects of changing managers.

## Repository Structure

```text
scripts/
├── 01_data_exploration.R
├── 02_feature_engineering.R
├── 03_bayesian_models.R
└── 04_model_comparison.R

outputs/
├── figures/
└── tables/
```

## Reproduce the Analysis

Restore the recorded R environment and run the scripts in order:

```r
install.packages("renv")
renv::restore()
```

```bash
Rscript scripts/01_data_exploration.R
Rscript scripts/02_feature_engineering.R
Rscript scripts/03_bayesian_models.R
Rscript scripts/04_model_comparison.R
```

A working CmdStan installation is required. Model fitting may take substantial time.

## Limitations

Managerial appointments are not random, and the data do not fully capture injuries, schedule difficulty, finances, tactics, or the circumstances leading to a change. Approximate leave-one-out diagnostics were unstable for some models, so those comparisons are treated as exploratory. The findings should not be interpreted causally.

## Tools

R, `brms`, Stan, `cmdstanr`, `posterior`, `loo`, and `renv`.

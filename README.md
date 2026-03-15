# Bayesian Modeling of Housing Prices
### Applied Bayesian Data Analysis — TU Dortmund University

**Authors:** Sadia Kiran (273947) · Chandrae Roy (273993)  
**Date:** March 2026

---

## Overview

This project applies Bayesian regression to the **Ames Housing dataset** to model residential sale prices. The central question is whether observable property features alone can explain price variation, or whether neighborhood-level differences remain significant after controlling for them.

Two models are estimated and compared:

| Model | Description |
|---|---|
| **Model 1** | Standard Bayesian linear regression with a single global intercept |
| **Model 2** | Hierarchical Bayesian regression with neighborhood-varying intercepts |

The response variable is `LogSalePrice` — the natural log of sale price — which reduces right skewness (from ~1.88 to ~0.12) and makes the response more suitable for Gaussian regression.

---

## Dataset

The [Ames Housing dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data) contains 2,919 observations and 81 variables describing residential property sales in Ames, Iowa. After filtering for complete sale price records, **1,460 observations** are used for modeling.

### Preprocessing

- **Structural missingness**: Missing values for features like basement quality, garage type, and fireplace were recoded as "no feature" categories; corresponding size variables set to zero.
- **Imputation**: `LotFrontage` missing values filled using the per-neighborhood median.
- **Feature engineering**: House age and remodeling age derived from available year variables; negative values corrected to zero.
- **Final dataset**: 1,460 observations × 84 variables.

### Predictors

Six predictors were selected based on domain relevance and correlation with `LogSalePrice`:

| Predictor | Correlation \|r\| |
|---|---|
| `OverallQual` — Overall housing quality | 0.817 |
| `GrLivArea` — Above-ground living area | 0.701 |
| `KitchenQual_Ord` — Kitchen quality | 0.668 |
| `GarageArea` — Garage area | 0.651 |
| `BsmtQual_Ord` — Basement quality | 0.616 |
| `TotalBsmtSF` — Total basement area | 0.612 |

All continuous predictors were **standardized** before model fitting to improve numerical stability and simplify prior specification.

The dataset contains **25 neighborhoods** with clearly varying baseline price levels, which directly motivates the hierarchical structure of Model 2.

---

## Models

### Model 1 — Standard Bayesian Linear Regression

$$y_i \sim \mathcal{N}(\mu_i, \sigma), \qquad \mu_i = \alpha + \sum_{k=1}^{6} \beta_k x_{ik}$$

A single global intercept $\alpha$ is shared across all observations.

**Priors:**

$$\alpha \sim \mathcal{N}(12.024,\ 0.5), \quad \beta_k \sim \mathcal{N}(0,\ 0.3), \quad \sigma \sim \text{HalfNormal}(0.4)$$

---

### Model 2 — Hierarchical Bayesian Regression

$$y_i \sim \mathcal{N}(\mu_i, \sigma), \qquad \mu_i = \alpha_{j[i]} + \sum_{k=1}^{6} \beta_k x_{ik}$$

Neighborhood-specific intercepts $\alpha_j$ are drawn from a common distribution:

$$\alpha_j \sim \mathcal{N}(\alpha,\ \sigma_\text{neigh})$$

This **partial pooling** approach shrinks neighborhoods with fewer observations toward the global mean, improving stability.

**Priors:**

$$\alpha \sim \mathcal{N}(12,\ 2), \quad \beta_k \sim \mathcal{N}(0,\ 1), \quad \sigma_\text{neigh} \sim \text{Exponential}(1), \quad \sigma \sim \text{Exponential}(2)$$

---

### Sampling Configuration

| Setting | Model 1 | Model 2 |
|---|---|---|
| Chains | 4 | 4 |
| Warm-up iterations | 2,000 | 3,000 |
| Posterior draws per chain | 3,000 | 2,000 |
| Total posterior samples | 12,000 | 8,000 |
| Sampler | NUTS | NUTS |

---

## Convergence Diagnostics

Both models converged cleanly with no issues.

| Diagnostic | Model 1 | Model 2 |
|---|---|---|
| Maximum $\hat{R}$ | 1.002 | 1.003 |
| Minimum ESS | 8,128 | 945 |
| Divergent transitions | 0 | 0 |

All $\hat{R}$ values are effectively 1.0, effective sample sizes exceed standard thresholds, and trace plots show well-mixed chains.

---

## Model Comparison

Models were compared using **Leave-One-Out Cross-Validation (LOO)** and the **Widely Applicable Information Criterion (WAIC)**. Higher ELPD = better predictive performance.

| Metric | Model 1 | Model 2 |
|---|---|---|
| LOO ELPD | 440.39 | **612.88** |
| LOO SE | 107.88 | 98.71 |
| $p_\text{LOO}$ | 36.89 | 57.46 |
| WAIC ELPD | 435.02 | **605.08** |
| WAIC SE | 112.58 | 105.42 |
| $p_\text{WAIC}$ | 42.25 | 65.26 |

**Model 2 outperforms Model 1 by a LOO ELPD difference of 172.49** (SE ≈ 20.28, Z-score = 8.51), providing strong evidence of genuinely better out-of-sample predictive performance.

---

## Results

Posterior coefficient estimates from the hierarchical model (Model 2):

| Predictor | Posterior Mean | 2.5% HDI | 97.5% HDI |
|---|---|---|---|
| Overall Quality | 0.111 | 0.095 | 0.125 |
| Above-ground Living Area | 0.113 | 0.101 | 0.124 |
| Kitchen Quality | 0.048 | 0.036 | 0.060 |
| Garage Area | 0.053 | 0.042 | 0.063 |
| Basement Quality | 0.037 | 0.025 | 0.049 |
| Total Basement Area | 0.027 | 0.016 | 0.039 |

All 95% HDI intervals exclude zero. **Overall quality** and **above-ground living area** are the strongest predictors (~0.11 increase in log sale price per standard deviation). Kitchen quality and garage area also show clear positive effects.

The posterior mean of the neighborhood-level standard deviation ($\sigma_\text{neigh} = 0.131$) compared to the residual standard deviation ($\sigma = 0.156$) demonstrates that **neighborhood explains a substantial share of price variation** beyond structural features alone.

---

## Limitations

- Only intercepts vary by neighborhood; a **varying-slopes** model could capture location-specific effects of features like living area or quality.
- Only **six predictors** are included; additional variables (lot size, bathroom count, remodeling history, exterior quality) would improve explanatory power.
- Linear effects are assumed on the standardized scale; some relationships may be **nonlinear**.
- A more thorough **prior sensitivity analysis** would strengthen robustness claims.

---

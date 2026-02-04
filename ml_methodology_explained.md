# Machine Learning Models & Algorithms Explained

## Executive Summary

This document explains the machine learning methodology used to predict RSP's win probability across Nepal's 165 FPTP constituencies for the 2082 election. We use an **ensemble approach** combining three different algorithms to produce robust predictions.

---

## Table of Contents

1. [Overview of the Approach](#1-overview-of-the-approach)
2. [Feature Engineering](#2-feature-engineering)
3. [Model 1: Random Forest Classifier](#3-model-1-random-forest-classifier)
4. [Model 2: Gradient Boosting Regressor](#4-model-2-gradient-boosting-regressor)
5. [Model 3: Logistic Regression](#5-model-3-logistic-regression)
6. [Ensemble Method](#6-ensemble-method)
7. [Clustering Algorithm (K-Means)](#7-clustering-algorithm-k-means)
8. [Interpreting the Results](#8-interpreting-the-results)

---

## 1. Overview of the Approach

### What Problem Are We Solving?

We want to predict: **"How likely is RSP to win each constituency in 2082?"**

This is a **supervised learning** problem where we use historical election data (2074, 2079) to train models that can estimate future win probabilities.

### Why Multiple Models?

No single algorithm is perfect. By combining multiple models (called **ensemble learning**), we:
- Reduce the risk of any one model's weaknesses
- Capture different patterns in the data
- Produce more reliable predictions

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Random Forest  │    │Gradient Boosting│    │    Logistic     │
│   (40% weight)  │    │   (40% weight)  │    │   Regression    │
│                 │    │                 │    │   (20% weight)  │
└────────┬────────┘    └────────┬────────┘    └────────┬────────┘
         │                      │                      │
         └──────────────────────┼──────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │   ENSEMBLE AVERAGE    │
                    │   Final Prediction    │
                    └───────────────────────┘
```

---

## 2. Feature Engineering

### What Are Features?

Features are the **input variables** the model uses to make predictions. Think of them as the "factors" that influence whether RSP can win.

### Our 16 Features (Grouped by Type)

#### Electoral Features (6)
| Feature | Description | Why It Matters |
|---------|-------------|----------------|
| `rsp_pct` | RSP vote share in 2079 (%) | Direct measure of existing support |
| `margin_pct` | Winner's margin as % of total votes | Smaller margins = more competitive |
| `fragmentation` | How split the vote was among candidates | More fragmentation = easier to win with less |
| `swing_2074_79` | RSP vote gain from 2074 to 2079 | Shows momentum and growth trend |
| `num_candidates` | Number of candidates in 2079 | More candidates often splits opposition |
| `total_votes` | Total votes cast | Larger electorates need different strategies |

#### Regional Features (5)
| Feature | Description | Why It Matters |
|---------|-------------|----------------|
| `hdi` | Human Development Index (provincial) | Development level affects voting patterns |
| `literacy` | Literacy rate (%) | Education correlates with awareness |
| `urban_pct` | Urban population (%) | RSP stronger in urban areas |
| `remittance_high` | High migration district flag | Remittance families have different concerns |
| `geo_class` | Terai vs Hill classification | Geographic voting patterns differ |

#### Strategic Features (5)
| Feature | Description | Why It Matters |
|---------|-------------|----------------|
| `anti_estab_index` | Votes to new parties + independents (%) | High = voters want change |
| `incumbent_lost` | Did 2074 winner lose in 2079? | Anti-incumbency signal |
| `uml_nc_winner` | Was winner from UML or NC? | Traditional party vulnerability |

### Feature Scaling

Before feeding features to the models, we **standardize** them:

```
Scaled Value = (Original Value - Mean) / Standard Deviation
```

This ensures all features are on the same scale (mean=0, std=1), so no single feature dominates just because it has larger numbers.

---

## 3. Model 1: Random Forest Classifier

### How It Works

Random Forest is like consulting **100 different experts** (decision trees), each trained on slightly different data, and taking a vote.

```
                    ┌─── Tree 1 ──→ "Win"
                    │
Input Features ─────┼─── Tree 2 ──→ "Lose"
                    │
                    ├─── Tree 3 ──→ "Win"
                    │
                    └─── ... (100 trees)
                    
                    Final Answer = Majority Vote
```

### Decision Tree Explained

Each tree asks a series of yes/no questions:

```
                    Is RSP % > 25%?
                   /              \
                 Yes              No
                 /                  \
        Is margin < 5000?      Is anti-estab > 30%?
           /        \              /        \
         Yes        No           Yes        No
          |          |            |          |
        WIN        WIN         MAYBE       LOSE
        (high)     (medium)
```

### Why "Random"?

1. **Random Sampling**: Each tree sees a random 70% of the data
2. **Random Features**: At each split, only some features are considered

This randomness prevents **overfitting** (memorizing the training data instead of learning patterns).

### Our Configuration
```python
RandomForestClassifier(
    n_estimators=100,    # 100 trees
    max_depth=10,        # Trees can be 10 levels deep
    random_state=42      # For reproducibility
)
```

### Output

The model outputs a **probability** (0-100%) that a constituency will be a "strong RSP seat" (defined as RSP getting ≥30% votes).

---

## 4. Model 2: Gradient Boosting Regressor

### How It Works

Gradient Boosting builds trees **sequentially**, where each new tree tries to correct the mistakes of previous trees.

```
Step 1: Build Tree 1 → Makes predictions → Calculate errors

Step 2: Build Tree 2 focusing on fixing Tree 1's errors
        ↓
Step 3: Build Tree 3 focusing on remaining errors
        ↓
... (100 iterations)

Final = Tree 1 + Tree 2 + Tree 3 + ... (weighted sum)
```

### The "Gradient" Part

The algorithm uses **gradient descent** to minimize prediction error:

```
Error = Actual RSP% - Predicted RSP%

Each new tree targets reducing this error
```

### Key Difference from Random Forest

| Aspect | Random Forest | Gradient Boosting |
|--------|---------------|-------------------|
| Tree training | Parallel (independent) | Sequential (builds on previous) |
| Combines results by | Averaging | Weighted sum |
| Handles outliers | Better | More sensitive |
| Risk of overfitting | Lower | Higher (needs careful tuning) |

### Our Configuration
```python
GradientBoostingRegressor(
    n_estimators=100,    # 100 sequential trees
    max_depth=5,         # Shallower trees (prevents overfitting)
    random_state=42
)
```

### Output

This model directly predicts **RSP vote percentage** (0-100), which we then convert to win probability.

---

## 5. Model 3: Logistic Regression

### How It Works

Logistic Regression is the simplest model. It finds a **linear equation** that separates "win" from "lose" cases.

```
Score = w₁×(RSP%) + w₂×(margin%) + w₃×(HDI) + ... + w₁₂×(feature₁₂)

Probability = 1 / (1 + e^(-Score))
```

### Visual Explanation

```
                    Probability
                         │
                    1.0 ─┤             ────────────
                         │           /
                         │          /
                    0.5 ─┤─────────/─────────────────
                         │        /
                         │       /
                    0.0 ─┤──────/
                         └─────┼─────┼─────┼─────▶ Score
                              -2     0     2
```

The "S-curve" (sigmoid function) converts any score into a probability between 0 and 1.

### Why Include It?

1. **Interpretable**: Coefficients tell us exactly how much each feature contributes
2. **Stable**: Less prone to overfitting
3. **Baseline**: Helps validate that complex models are actually better

### Our Configuration
```python
LogisticRegression(
    max_iter=1000,       # Maximum optimization steps
    random_state=42
)
```

---

## 6. Ensemble Method

### Combining the Models

We take a **weighted average** of all three models:

```
Final Probability = (0.40 × RF_prob) + (0.40 × GB_pred) + (0.20 × LR_prob)
```

### Why These Weights?

| Model | Weight | Reasoning |
|-------|--------|-----------|
| Random Forest | 40% | Best at handling mixed data types |
| Gradient Boosting | 40% | Best predictive accuracy |
| Logistic Regression | 20% | Stable baseline, prevents overfitting |

### Calibration Adjustment

Raw model outputs don't directly translate to real win probabilities. We apply a calibration:

```python
# Normalize based on maximum RSP performance
win_prob = ensemble_prob × (80 / max_rsp_vote_share)

# Bonus for constituencies RSP already won
if constituency_won_in_2079:
    win_prob += 15

# Cap between 5% and 95%
win_prob = max(5, min(95, win_prob))
```

---

## 7. Clustering Algorithm (K-Means)

### Purpose

After calculating win probabilities, we group constituencies into **3 strategic tiers** using K-Means clustering.

### How K-Means Works

1. **Initialize**: Place 3 random "cluster centers"
2. **Assign**: Each constituency goes to its nearest center
3. **Update**: Move centers to the average of their assigned points
4. **Repeat**: Until centers stop moving

```
Iteration 1:         Iteration 2:         Final:
    ×                    ×                   ★
   ·  ·                 · ·                 · ·
  ·    ·       →       ·   ·      →        ·   ·
 ×      ×             ★     ★             ★     ★
  ·    ·               ·   ·               ·   ·
   ·  ·                 · ·                 · ·
    
× = initial centers    ★ = final centers
· = data points
```

### Our Clustering Features

We cluster on three dimensions:
1. Win probability (main factor)
2. RSP vote share (current strength)
3. Margin percentage (competitiveness)

### Tier Assignment

After clustering, we label based on average win probability:

| Cluster Avg Probability | Tier Label |
|-------------------------|------------|
| Highest | HIGH_WIN |
| Middle | COMPETITIVE |
| Lowest | LOW_WIN |

---

## 8. Interpreting the Results

### Feature Importance

The model tells us which features matter most:

| Rank | Feature | Importance | Interpretation |
|------|---------|------------|----------------|
| 1 | anti_estab_index | 36.1% | **Anti-establishment sentiment is the #1 predictor** |
| 2 | rsp_pct | 32.5% | Past RSP performance strongly predicts future |
| 3 | swing_2074_79 | 21.5% | Momentum matters |
| 4 | fragmentation | 5.9% | Split votes help newcomers |
| 5 | num_candidates | 1.4% | Minor effect |

### What This Means Strategically

1. **Target anti-establishment voters**: Constituencies where voters rejected traditional parties have highest RSP potential
2. **Build on existing support**: Where RSP already has >20%, invest to push over winning threshold
3. **Ride momentum**: Focus on areas showing growth trend from 2074→2079

### Model Limitations

1. **2082 is unpredictable**: Models assume patterns continue, but elections can surprise
2. **No candidate factor**: Individual candidate quality isn't captured
3. **No coalition dynamics**: Alliances could change everything
4. **Limited to available data**: More granular data would improve accuracy

---

## Appendix: Technical Details

### Libraries Used
```python
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score
```

### Cross-Validation

We validated using 5-fold cross-validation:
- Split data into 5 parts
- Train on 4 parts, test on 1
- Repeat 5 times, average the results

This ensures the model works on unseen data, not just memorized training data.

### Reproducibility

All models use `random_state=42` to ensure:
- Anyone running the same code gets identical results
- Results can be verified and audited

---

*Document generated: February 3, 2026*
*For questions about methodology, refer to ml_model.py*

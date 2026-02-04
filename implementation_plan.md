# RSP Win Probability Analysis - ML Implementation Plan

## Objective
Build ML-based win probability model for 165 constituencies using multi-source data

---

## Data Sources (Collected)

### Electoral Data
| Source | Data Points |
|--------|-------------|
| 2079 FPTP Results | 165 constituencies, 2411 candidates |
| 2074 FPTP Results | 165 constituencies, 1965 candidates |
| Vote Swing 2074→2079 | Party-wise PR shifts |

### Socioeconomic Indicators
| Metric | Source | Value |
|--------|--------|-------|
| Literacy Rate | Census 2021 | 76.3% national, by province |
| HDI | UNDP 2022 | 0.601 national, by province |
| Urbanization | Census 2021 | 66% urban municipalities |
| Youth Unemployment | 2024 | 20.8% |
| Remittance/GDP | 2024 | 22.8% |

### Political Factors
| Factor | Finding |
|--------|---------|
| Anti-incumbency | UML lost 43 seats (121→78) |
| Gen Z Movement | Strong urban support for RSP |
| Exit Polls | Balen 83%, Rabi 78% approval |
| RSP 2082 Candidates | 164 constituencies covered |

---

## Feature Engineering (16 Features)

### Electoral Features (6)
1. `rsp_vote_share_2079` - RSP % in 2079
2. `margin_2079` - Winner margin in votes
3. `margin_percent` - Margin as % of total
4. `vote_fragmentation` - Number of candidates / Herfindahl index
5. `swing_2074_2079` - RSP growth from 2074 to 2079
6. `turnout_proxy` - Total votes / estimated voters

### Regional Features (5)
7. `province_hdi` - Provincial HDI score
8. `province_literacy` - Provincial literacy rate
9. `urban_rural` - Urban vs rural classification
10. `rsp_province_strength` - RSP average in province
11. `geographic_cluster` - Terai/Hill/Mountain

### Strategic Features (5)
12. `incumbent_weakness` - UML/NC seat change 2074→2079
13. `anti_establishment_index` - Independent + new party votes
14. `youth_demographic` - Youth voter proportion estimate
15. `remittance_migration` - High migration district flag
16. `key_battle_flag` - Flagship constituency indicator

---

## ML Models (Ensemble Approach)

### Model 1: Random Forest Classifier
- Binary classification (WIN/LOSS threshold >50%)
- Feature importance analysis

### Model 2: Gradient Boosting Regressor
- Win probability 0-100%
- XGBoost-style boosting

### Model 3: Logistic Regression
- Interpretable coefficients
- Baseline comparison

### Ensemble: Weighted Average
- RF: 40%, GB: 40%, LR: 20%
- Calibrated probabilities

---

## Clustering Strategy (3 Tiers)

### Method: K-Means + Probability Thresholds

| Cluster | Win Probability | Description |
|---------|-----------------|-------------|
| **HIGH WIN** | >60% | Strongholds + winnable |
| **COMPETITIVE** | 30-60% | Battleground seats |
| **LOW WIN** | <30% | Development focus |

---

## Output Files (RSP_Strategic_Analysis folder)

### Data Files
- `constituency_features.csv` - All 165 with 16 features
- `win_probability_predictions.csv` - ML predictions
- `cluster_assignments.csv` - Tier assignments

### Reports
- `model_performance_report.md` - Accuracy metrics
- `feature_importance.png` - Visualization
- `cluster_analysis.md` - Tier characteristics

### Dashboard
- `RSP_ML_Dashboard.html` - Interactive visualization

---

## Verification Plan

1. Cross-validation (5-fold) on 2079 data
2. Backtesting on 2074→2079 prediction
3. ROC-AUC and precision-recall metrics
4. Calibration plot for probability accuracy

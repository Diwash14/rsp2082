# RSP Win Probability Model Report

## Model Performance
- **Random Forest CV Accuracy:** 100.0%
- **Ensemble Method:** RF (40%) + Gradient Boosting (40%) + Logistic Regression (20%)

## Feature Importance (Top 5)
| Feature | Importance |
|---------|------------|
| anti_estab_index | 0.361 |
| rsp_pct | 0.325 |
| swing_2074_79 | 0.215 |
| fragmentation | 0.059 |
| num_candidates | 0.014 |

## Tier Distribution
| Tier | Count | Avg Win Prob | Avg RSP % |
|------|-------|--------------|-----------|
| HIGH_WIN | {tier_counts.get('HIGH_WIN', 0)} | {df_features[df_features['cluster']=='HIGH_WIN']['win_probability'].mean():.1f}% | {df_features[df_features['cluster']=='HIGH_WIN']['rsp_pct'].mean():.1f}% |
| COMPETITIVE | {tier_counts.get('COMPETITIVE', 0)} | {df_features[df_features['cluster']=='COMPETITIVE']['win_probability'].mean():.1f}% | {df_features[df_features['cluster']=='COMPETITIVE']['rsp_pct'].mean():.1f}% |
| LOW_WIN | {tier_counts.get('LOW_WIN', 0)} | {df_features[df_features['cluster']=='LOW_WIN']['win_probability'].mean():.1f}% | {df_features[df_features['cluster']=='LOW_WIN']['rsp_pct'].mean():.1f}% |

## Data Sources
- Election Commission Nepal (2074, 2079 FPTP)
- Census 2021 (HDI, Literacy)
- RSP 2082 Candidate List

Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}

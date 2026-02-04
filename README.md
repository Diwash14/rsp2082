# RSP Strategic Constituency Analysis 2082

An ML-based strategic analysis tool for predicting RSP's win probability across Nepal's 165 FPTP constituencies for the 2082 general election.

## 🎯 Overview

This project uses machine learning ensemble methods to analyze electoral data and predict constituency-level win probabilities for the Rastriya Swatantra Party (RSP) in Nepal's upcoming 2082 election (March 5, 2026).

## 📊 Key Features

- **16 Engineered Features**: Electoral, regional, and strategic factors
- **3-Model Ensemble**: Random Forest + Gradient Boosting + Logistic Regression
- **K-Means Clustering**: Constituencies grouped into 3 win probability tiers
- **Interactive Dashboard**: HTML-based visualization with search, filters, and detail pages

## 📁 Files

| File | Description |
|------|-------------|
| `RSP_ML_Dashboard.html` | Interactive dashboard (open in browser) |
| `constituency_features.csv` | All 165 constituencies with 16 features |
| `high_win_constituencies.csv` | HIGH_WIN tier (24 seats) |
| `competitive_constituencies.csv` | COMPETITIVE tier (30 seats) |
| `low_win_constituencies.csv` | LOW_WIN tier (111 seats) |
| `ml_model.py` | ML pipeline script |
| `model_report.md` | Model performance report |
| `implementation_plan.md` | Methodology overview |
| `ml_methodology_explained.md` | Detailed algorithm explanations |
| `feature_importance.csv` | Feature weights |

## 🔬 Methodology

### Feature Engineering
- **Electoral**: RSP vote share, margin, fragmentation, vote swing
- **Regional**: HDI, literacy rate, urbanization, remittance patterns
- **Strategic**: Anti-establishment index, incumbency factors

### ML Models
| Model | Weight | Purpose |
|-------|--------|---------|
| Random Forest | 40% | Handles mixed data, feature importance |
| Gradient Boosting | 40% | Best predictive accuracy |
| Logistic Regression | 20% | Stable baseline |

### Key Findings
Top predictive features:
1. Anti-establishment index (36.1%)
2. RSP 2079 vote share (32.5%)
3. Vote swing 2074→2079 (21.5%)

## 🚀 Usage

1. Open `RSP_ML_Dashboard.html` in a browser
2. Use tier tabs to filter constituencies
3. Search by name or filter by province
4. Click any card for detailed analysis

## 📈 Tier Distribution

| Tier | Count | Description |
|------|-------|-------------|
| **HIGH_WIN** | 24 | >60% win probability |
| **COMPETITIVE** | 30 | 30-60% probability |
| **LOW_WIN** | 111 | <30% probability |

## 📚 Data Sources

- Election Commission Nepal (2074, 2079 FPTP results)
- National Census 2021 (HDI, literacy)
- RSP 2082 Candidate List

## 🛠️ Requirements

```
pandas
numpy
scikit-learn
openpyxl
```

---
*Generated: February 2026*

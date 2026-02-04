"""
RSP Win Probability ML Model
Advanced constituency analysis with ensemble learning
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.cluster import KMeans
import json
import os
import warnings
warnings.filterwarnings('ignore')

# Create output directory
os.makedirs('RSP_Strategic_Analysis', exist_ok=True)

print("="*80)
print("RSP WIN PROBABILITY ML MODEL")
print("="*80)

# =============================================================================
# 1. LOAD AND PROCESS DATA
# =============================================================================
print("\n[1/6] Loading election data...")

df_2079 = pd.read_excel('Election Result_ 2074 and 2079 FPTP.xlsx', sheet_name='2079 FPTP')
df_2079.columns = ['Pradesh', 'District', 'Constituency', 'Candidate', 'Gender', 'Party', 'Votes', 'Rank', 'Status']

df_2074 = pd.read_excel('Election Result_ 2074 and 2079 FPTP.xlsx', sheet_name='2074 FPTP')
df_2074.columns = ['Pradesh', 'District', 'Constituency', 'Candidate', 'Gender', 'Party', 'Votes', 'Rank', 'Status']

# Load 2082 candidates using glob to handle Nepali filename
import glob
candidate_files = glob.glob('*2082*.xlsx') + glob.glob('*उम्मेदवार*.xlsx')
if candidate_files:
    df_2082 = pd.read_excel(candidate_files[0])
    print(f"   2079: {len(df_2079)} rows, 2074: {len(df_2074)} rows, 2082 candidates: {len(df_2082)} rows")
else:
    df_2082 = pd.DataFrame()
    print(f"   2079: {len(df_2079)} rows, 2074: {len(df_2074)} rows, 2082 candidates: NOT FOUND")

# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================
print("\n[2/6] Engineering features...")

# Provincial data from web research
province_data = {
    'प्रदेश १': {'hdi': 0.580, 'literacy': 79.7, 'urban': 55, 'remit_high': True, 'name': 'Koshi'},
    'प्रदेश २': {'hdi': 0.519, 'literacy': 63.5, 'urban': 25, 'remit_high': True, 'name': 'Madhesh'},
    'बाग्मती प्रदेश': {'hdi': 0.669, 'literacy': 82.1, 'urban': 77, 'remit_high': False, 'name': 'Bagmati'},
    'गण्डकी प्रदेश': {'hdi': 0.621, 'literacy': 81.7, 'urban': 60, 'remit_high': True, 'name': 'Gandaki'},
    'लुम्बिनी प्रदेश': {'hdi': 0.563, 'literacy': 78.1, 'urban': 50, 'remit_high': True, 'name': 'Lumbini'},
    'कर्णाली प्रदेश': {'hdi': 0.538, 'literacy': 76.1, 'urban': 48, 'remit_high': False, 'name': 'Karnali'},
    'सुदूरपश्चिम प्रदेश': {'hdi': 0.547, 'literacy': 76.2, 'urban': 52, 'remit_high': False, 'name': 'Sudurpaschim'}
}

# Geographic classification
def get_geo_class(district):
    terai = ['झापा', 'मोरङ्ग', 'सुनसरी', 'सप्तरी', 'सिराहा', 'धनुषा', 'महोत्तरी', 'सर्लाही', 
             'रौतहट', 'बारा', 'पर्सा', 'चितवन', 'नवलपरासी', 'रुपन्देही', 'कपिलवस्तु', 
             'दाङ', 'बाँके', 'बर्दिया', 'कैलाली', 'कञ्चनपुर']
    return 'Terai' if any(t in district for t in terai) else 'Hill'

# Process constituencies
features = []
for (pradesh, district, const), group in df_2079.groupby(['Pradesh', 'District', 'Constituency']):
    const_id = f"{district}-{const}"
    total = group['Votes'].sum()
    sorted_grp = group.sort_values('Votes', ascending=False)
    
    winner = sorted_grp.iloc[0]
    runner = sorted_grp.iloc[1] if len(sorted_grp) > 1 else None
    
    # RSP/Independent votes
    indep = group[group['Party'].str.contains('स्वतन्त्र|swatantra', case=False, na=False)]
    rsp_votes = indep['Votes'].sum() if len(indep) > 0 else 0
    rsp_pct = rsp_votes / total * 100 if total > 0 else 0
    rsp_candidate = indep.iloc[0]['Candidate'] if len(indep) > 0 else None
    rsp_won = 1 if len(indep) > 0 and indep.iloc[0]['Status'] == 'Elected' else 0
    
    margin = int(winner['Votes'] - runner['Votes']) if runner is not None else 0
    margin_pct = margin / total * 100 if total > 0 else 0
    
    # Vote fragmentation (effective number of parties)
    vote_shares = (group['Votes'] / total).values
    hhi = np.sum(vote_shares ** 2)
    fragmentation = 1 / hhi if hhi > 0 else 1
    
    # 2074 comparison for swing
    const_2074 = df_2074[(df_2074['District'] == district) & (df_2074['Constituency'] == const)]
    if len(const_2074) > 0:
        total_2074 = const_2074['Votes'].sum()
        indep_2074 = const_2074[const_2074['Party'].str.contains('स्वतन्त्र|swatantra', case=False, na=False)]
        rsp_pct_2074 = indep_2074['Votes'].sum() / total_2074 * 100 if total_2074 > 0 else 0
        swing = rsp_pct - rsp_pct_2074
        
        # Incumbent analysis
        winner_2074 = const_2074.sort_values('Votes', ascending=False).iloc[0]
        incumbent_lost = 1 if winner_2074['Party'] != winner['Party'] else 0
    else:
        swing = rsp_pct
        incumbent_lost = 0
    
    # Province data
    prov = province_data.get(pradesh, {'hdi': 0.55, 'literacy': 75, 'urban': 50, 'remit_high': False, 'name': 'Unknown'})
    
    # Anti-establishment index (new parties + independents)
    new_party_votes = group[group['Party'].str.contains('स्वतन्त्र|नयाँ|जसपा|राप्रपा', case=False, na=False)]['Votes'].sum()
    anti_estab = new_party_votes / total * 100 if total > 0 else 0
    
    # Winner party for incumbency
    winner_party = winner['Party']
    is_uml_nc = 1 if 'एमाले' in winner_party or 'नेपाली कांग्रेस' in winner_party else 0
    
    # All candidates
    candidates = []
    for _, c in sorted_grp.head(5).iterrows():
        candidates.append({
            'name': c['Candidate'],
            'party': str(c['Party'])[:50],
            'votes': int(c['Votes']),
            'pct': round(c['Votes']/total*100, 1)
        })
    
    features.append({
        'const_id': const_id,
        'district': str(district),
        'const_num': str(const),
        'province': prov['name'],
        'province_np': pradesh,
        'geo_class': get_geo_class(district),
        # Electoral features
        'rsp_pct': round(rsp_pct, 2),
        'rsp_votes': int(rsp_votes),
        'rsp_won_2079': rsp_won,
        'margin': margin,
        'margin_pct': round(margin_pct, 2),
        'total_votes': int(total),
        'num_candidates': len(group),
        'fragmentation': round(fragmentation, 2),
        'swing_2074_79': round(swing, 2),
        # Regional features
        'hdi': prov['hdi'],
        'literacy': prov['literacy'],
        'urban_pct': prov['urban'],
        'remittance_high': 1 if prov['remit_high'] else 0,
        # Strategic features
        'anti_estab_index': round(anti_estab, 2),
        'incumbent_lost': incumbent_lost,
        'uml_nc_winner': is_uml_nc,
        # Info
        'winner_2079': winner['Candidate'],
        'winner_party': str(winner['Party'])[:50],
        'rsp_candidate': rsp_candidate,
        'candidates': candidates
    })

df_features = pd.DataFrame(features)
print(f"   Created {len(df_features)} constituency feature vectors with {len(features[0])} features")

# =============================================================================
# 3. ML MODEL TRAINING
# =============================================================================
print("\n[3/6] Training ML models...")

# Prepare features for ML
feature_cols = ['rsp_pct', 'margin_pct', 'fragmentation', 'swing_2074_79', 
                'hdi', 'literacy', 'urban_pct', 'remittance_high',
                'anti_estab_index', 'incumbent_lost', 'uml_nc_winner', 'num_candidates']

X = df_features[feature_cols].fillna(0).values
y_class = (df_features['rsp_pct'] >= 30).astype(int).values  # Binary target
y_reg = df_features['rsp_pct'].values  # Regression target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Model 1: Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_scaled, y_class)
rf_proba = rf.predict_proba(X_scaled)[:, 1] * 100

# Model 2: Gradient Boosting Regressor
gb = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
gb.fit(X_scaled, y_reg)
gb_pred = np.clip(gb.predict(X_scaled), 0, 100)

# Model 3: Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_scaled, y_class)
lr_proba = lr.predict_proba(X_scaled)[:, 1] * 100

# Ensemble: Weighted average
ensemble_prob = (rf_proba * 0.4 + gb_pred * 0.4 + lr_proba * 0.2)

# Normalize to win probability (scale based on RSP max vote share)
max_rsp = df_features['rsp_pct'].max()
win_prob = np.clip(ensemble_prob * (80 / max_rsp) + df_features['rsp_won_2079'] * 15, 5, 95)

df_features['rf_prob'] = np.round(rf_proba, 1)
df_features['gb_pred'] = np.round(gb_pred, 1)
df_features['lr_prob'] = np.round(lr_proba, 1)
df_features['win_probability'] = np.round(win_prob, 1)

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print(f"   Random Forest CV: {cross_val_score(rf, X_scaled, y_class, cv=5).mean():.3f}")
print(f"   Top features: {list(feature_importance.head(3)['feature'])}")

# =============================================================================
# 4. CLUSTERING INTO 3 TIERS
# =============================================================================
print("\n[4/6] Clustering into 3 tiers...")

# Use win probability for clustering
cluster_features = df_features[['win_probability', 'rsp_pct', 'margin_pct']].fillna(0).values
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(cluster_features)

# Map clusters to meaningful tiers based on win probability
cluster_means = [(c, df_features.loc[clusters == c, 'win_probability'].mean()) for c in range(3)]
cluster_means.sort(key=lambda x: x[1], reverse=True)

tier_map = {cluster_means[0][0]: 'HIGH_WIN', cluster_means[1][0]: 'COMPETITIVE', cluster_means[2][0]: 'LOW_WIN'}
df_features['cluster'] = [tier_map[c] for c in clusters]

# Tier summary
tier_counts = df_features['cluster'].value_counts()
print(f"   HIGH_WIN: {tier_counts.get('HIGH_WIN', 0)}")
print(f"   COMPETITIVE: {tier_counts.get('COMPETITIVE', 0)}")
print(f"   LOW_WIN: {tier_counts.get('LOW_WIN', 0)}")

# =============================================================================
# 5. MERGE 2082 CANDIDATE DATA
# =============================================================================
print("\n[5/6] Adding 2082 candidate data...")

# Process 2082 candidates
candidates_2082 = {}
for _, row in df_2082.iterrows():
    try:
        district = str(row.iloc[1]) if pd.notna(row.iloc[1]) else ''
        const = str(row.iloc[2]) if pd.notna(row.iloc[2]) else ''
        candidate = str(row.iloc[3]) if pd.notna(row.iloc[3]) else ''
        if district and const:
            key = f"{district}-{const}"
            candidates_2082[key] = candidate
    except:
        continue

df_features['rsp_2082_candidate'] = df_features['const_id'].map(candidates_2082)
matched = df_features['rsp_2082_candidate'].notna().sum()
print(f"   Matched {matched} RSP 2082 candidates to constituencies")

# =============================================================================
# 6. SAVE OUTPUTS
# =============================================================================
print("\n[6/6] Saving outputs...")

# Save feature dataset
output_cols = ['const_id', 'district', 'province', 'geo_class', 'rsp_pct', 'margin', 
               'win_probability', 'cluster', 'rsp_candidate', 'rsp_2082_candidate',
               'winner_2079', 'winner_party', 'hdi', 'literacy', 'anti_estab_index']
df_features[output_cols].to_csv('RSP_Strategic_Analysis/constituency_features.csv', index=False)

# Feature importance
feature_importance.to_csv('RSP_Strategic_Analysis/feature_importance.csv', index=False)

# Tier-wise files
for tier in ['HIGH_WIN', 'COMPETITIVE', 'LOW_WIN']:
    tier_df = df_features[df_features['cluster'] == tier][output_cols]
    tier_df.to_csv(f'RSP_Strategic_Analysis/{tier.lower()}_constituencies.csv', index=False)

print(f"   Saved CSV files to RSP_Strategic_Analysis/")

# =============================================================================
# 7. GENERATE INTERACTIVE DASHBOARD
# =============================================================================
print("\n[BONUS] Generating interactive dashboard...")

# Convert to JSON for dashboard
constituencies_json = []
for _, row in df_features.iterrows():
    constituencies_json.append({
        'id': row['const_id'],
        'district': row['district'],
        'province': row['province'],
        'geo': row['geo_class'],
        'tier': row['cluster'],
        'win_prob': float(row['win_probability']),
        'rsp_pct': float(row['rsp_pct']),
        'margin': int(row['margin']),
        'total': int(row['total_votes']),
        'hdi': float(row['hdi']),
        'literacy': float(row['literacy']),
        'anti_estab': float(row['anti_estab_index']),
        'winner': row['winner_2079'],
        'winner_party': row['winner_party'],
        'rsp_2079': row['rsp_candidate'],
        'rsp_2082': row['rsp_2082_candidate'],
        'candidates': row['candidates']
    })

# Sort by tier and win probability
tier_order = {'HIGH_WIN': 0, 'COMPETITIVE': 1, 'LOW_WIN': 2}
constituencies_json.sort(key=lambda x: (tier_order[x['tier']], -x['win_prob']))

# Dashboard HTML
html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RSP ML Strategic Dashboard 2082</title>
    <style>
        :root {
            --high: #10b981; --competitive: #f59e0b; --low: #ef4444;
            --bg: #0f172a; --card: #1e293b; --text: #f1f5f9; --muted: #94a3b8;
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: system-ui, sans-serif; background: var(--bg); color: var(--text); }
        .header { background: linear-gradient(135deg, #1e293b, #0f172a); padding: 20px; text-align: center; border-bottom: 3px solid #6366f1; }
        .header h1 { font-size: 2em; background: linear-gradient(90deg, #6366f1, #ec4899); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .stats { display: flex; justify-content: center; gap: 20px; margin: 15px 0; flex-wrap: wrap; }
        .stat { background: var(--card); padding: 15px 25px; border-radius: 10px; text-align: center; }
        .stat .num { font-size: 1.8em; font-weight: bold; }
        .tabs { display: flex; justify-content: center; gap: 10px; padding: 15px; background: #1e293b; flex-wrap: wrap; }
        .tab { padding: 12px 25px; border: none; border-radius: 20px; cursor: pointer; font-weight: 600; transition: all 0.2s; }
        .tab.active { transform: scale(1.05); }
        .tab.high { background: var(--high); color: #fff; }
        .tab.comp { background: var(--competitive); color: #000; }
        .tab.low { background: var(--low); color: #fff; }
        .tab.all { background: #6366f1; color: #fff; }
        .controls { display: flex; justify-content: center; gap: 10px; padding: 15px; flex-wrap: wrap; }
        .search { padding: 10px 20px; width: 280px; border: 2px solid #374151; border-radius: 20px; background: var(--card); color: var(--text); }
        .filter { padding: 10px 15px; border: 2px solid #374151; border-radius: 20px; background: var(--card); color: var(--text); }
        .container { max-width: 1500px; margin: 0 auto; padding: 15px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 15px; }
        .card { background: var(--card); border-radius: 12px; padding: 18px; cursor: pointer; transition: all 0.2s; position: relative; overflow: hidden; }
        .card:hover { transform: translateY(-3px); box-shadow: 0 10px 30px rgba(0,0,0,0.3); }
        .card.HIGH_WIN { border-left: 4px solid var(--high); }
        .card.COMPETITIVE { border-left: 4px solid var(--competitive); }
        .card.LOW_WIN { border-left: 4px solid var(--low); }
        .card .name { font-size: 1.2em; font-weight: bold; margin-bottom: 5px; }
        .card .meta { color: var(--muted); font-size: 0.9em; margin-bottom: 12px; }
        .card .stats-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }
        .card .stat-box { background: rgba(0,0,0,0.2); padding: 10px; border-radius: 8px; text-align: center; }
        .card .stat-box .val { font-size: 1.3em; font-weight: bold; }
        .card .stat-box .lbl { font-size: 0.75em; color: var(--muted); }
        .badge { position: absolute; top: 12px; right: 12px; padding: 4px 10px; border-radius: 10px; font-size: 0.7em; font-weight: bold; }
        .badge.HIGH_WIN { background: var(--high); }
        .badge.COMPETITIVE { background: var(--competitive); color: #000; }
        .badge.LOW_WIN { background: var(--low); }
        .prob-bar { height: 8px; background: #374151; border-radius: 4px; overflow: hidden; margin-top: 10px; }
        .prob-fill { height: 100%; border-radius: 4px; transition: width 0.3s; }
        .modal { display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.85); z-index: 1000; overflow-y: auto; }
        .modal.active { display: flex; justify-content: center; align-items: flex-start; padding: 40px 20px; }
        .modal-content { background: var(--card); width: 100%; max-width: 700px; border-radius: 15px; padding: 25px; position: relative; }
        .modal-close { position: absolute; top: 15px; right: 15px; width: 35px; height: 35px; border: none; border-radius: 50%; background: #ef4444; color: #fff; font-size: 1.2em; cursor: pointer; }
        .modal h2 { font-size: 1.8em; margin-bottom: 5px; color: #6366f1; }
        .modal .sub { color: var(--muted); margin-bottom: 20px; }
        .modal-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 20px; }
        .modal-stat { background: rgba(0,0,0,0.3); padding: 15px; border-radius: 10px; text-align: center; }
        .modal-stat .val { font-size: 1.6em; font-weight: bold; }
        .modal-stat .lbl { font-size: 0.85em; color: var(--muted); }
        .section { margin-top: 20px; padding: 15px; background: rgba(0,0,0,0.2); border-radius: 10px; }
        .section h4 { color: #f59e0b; margin-bottom: 10px; }
        .cand-item { display: flex; align-items: center; padding: 10px; background: rgba(0,0,0,0.2); border-radius: 8px; margin-bottom: 8px; }
        .cand-rank { width: 30px; height: 30px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: bold; margin-right: 12px; }
        .cand-rank.r1 { background: gold; color: #000; }
        .cand-rank.r2 { background: silver; color: #000; }
        .cand-rank.r3 { background: #cd7f32; color: #000; }
        .cand-info { flex: 1; }
        .cand-name { font-weight: bold; }
        .cand-party { font-size: 0.85em; color: var(--muted); }
        .cand-votes { text-align: right; font-weight: bold; }
        .rsp-box { background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(236,72,153,0.1)); border: 2px solid #6366f1; padding: 15px; border-radius: 10px; margin-top: 15px; }
        .footer { text-align: center; padding: 20px; color: var(--muted); border-top: 1px solid #374151; margin-top: 30px; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🗳️ RSP ML Strategic Dashboard 2082</h1>
        <p style="color: var(--muted);">Machine Learning Win Probability Analysis | Election: March 5, 2026</p>
        <div class="stats">
            <div class="stat"><span class="num" style="color: var(--high);">''' + str(tier_counts.get('HIGH_WIN', 0)) + '''</span><br>High Win</div>
            <div class="stat"><span class="num" style="color: var(--competitive);">''' + str(tier_counts.get('COMPETITIVE', 0)) + '''</span><br>Competitive</div>
            <div class="stat"><span class="num" style="color: var(--low);">''' + str(tier_counts.get('LOW_WIN', 0)) + '''</span><br>Low Win</div>
            <div class="stat"><span class="num">165</span><br>Total</div>
        </div>
    </div>
    <div class="tabs">
        <button class="tab all active" onclick="filter('all')">All (165)</button>
        <button class="tab high" onclick="filter('HIGH_WIN')">High Win (''' + str(tier_counts.get('HIGH_WIN', 0)) + ''')</button>
        <button class="tab comp" onclick="filter('COMPETITIVE')">Competitive (''' + str(tier_counts.get('COMPETITIVE', 0)) + ''')</button>
        <button class="tab low" onclick="filter('LOW_WIN')">Low Win (''' + str(tier_counts.get('LOW_WIN', 0)) + ''')</button>
    </div>
    <div class="controls">
        <input type="text" class="search" id="search" placeholder="🔍 Search constituency..." oninput="render()">
        <select class="filter" id="province" onchange="render()">
            <option value="">All Provinces</option>
            <option value="Koshi">Koshi</option>
            <option value="Madhesh">Madhesh</option>
            <option value="Bagmati">Bagmati</option>
            <option value="Gandaki">Gandaki</option>
            <option value="Lumbini">Lumbini</option>
            <option value="Karnali">Karnali</option>
            <option value="Sudurpaschim">Sudurpaschim</option>
        </select>
        <select class="filter" id="sort" onchange="render()">
            <option value="prob">Sort: Win Probability</option>
            <option value="rsp">Sort: RSP Vote %</option>
            <option value="margin">Sort: Margin (closest)</option>
        </select>
    </div>
    <div class="container"><div class="grid" id="grid"></div></div>
    <div class="modal" id="modal" onclick="if(event.target===this)closeModal()">
        <div class="modal-content"><button class="modal-close" onclick="closeModal()">×</button><div id="modal-body"></div></div>
    </div>
    <div class="footer">
        <p>ML Models: Random Forest (40%) + Gradient Boosting (40%) + Logistic Regression (20%)</p>
        <p>Data: Election Commission Nepal 2074/2079 | Generated: Feb 2026</p>
    </div>
    <script>
const data = ''' + json.dumps(constituencies_json, ensure_ascii=False) + ''';
let currentTier = 'all';

function filter(tier) {
    currentTier = tier;
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    event.target.classList.add('active');
    render();
}

function render() {
    const search = document.getElementById('search').value.toLowerCase();
    const province = document.getElementById('province').value;
    const sort = document.getElementById('sort').value;
    
    let filtered = data.filter(c => {
        if (currentTier !== 'all' && c.tier !== currentTier) return false;
        if (province && c.province !== province) return false;
        if (search && !c.id.toLowerCase().includes(search) && !c.district.toLowerCase().includes(search)) return false;
        return true;
    });
    
    filtered.sort((a, b) => {
        if (sort === 'rsp') return b.rsp_pct - a.rsp_pct;
        if (sort === 'margin') return a.margin - b.margin;
        return b.win_prob - a.win_prob;
    });
    
    const grid = document.getElementById('grid');
    grid.innerHTML = filtered.map(c => {
        const probColor = c.tier === 'HIGH_WIN' ? 'var(--high)' : c.tier === 'COMPETITIVE' ? 'var(--competitive)' : 'var(--low)';
        return `
            <div class="card ${c.tier}" onclick="openModal('${c.id}')">
                <span class="badge ${c.tier}">${c.tier.replace('_', ' ')}</span>
                <div class="name">${c.id}</div>
                <div class="meta">${c.province} • ${c.geo}</div>
                <div class="stats-row">
                    <div class="stat-box"><div class="val" style="color:${probColor}">${c.win_prob}%</div><div class="lbl">Win Prob</div></div>
                    <div class="stat-box"><div class="val">${c.rsp_pct}%</div><div class="lbl">RSP 2079</div></div>
                    <div class="stat-box"><div class="val">${c.margin.toLocaleString()}</div><div class="lbl">Margin</div></div>
                </div>
                <div class="prob-bar"><div class="prob-fill" style="width:${c.win_prob}%;background:${probColor}"></div></div>
            </div>
        `;
    }).join('');
}

function openModal(id) {
    const c = data.find(x => x.id === id);
    if (!c) return;
    
    const probColor = c.tier === 'HIGH_WIN' ? 'var(--high)' : c.tier === 'COMPETITIVE' ? 'var(--competitive)' : 'var(--low)';
    
    let candHTML = '';
    if (c.candidates) {
        c.candidates.forEach((cand, i) => {
            const rankClass = i === 0 ? 'r1' : i === 1 ? 'r2' : i === 2 ? 'r3' : '';
            candHTML += `
                <div class="cand-item">
                    <div class="cand-rank ${rankClass}">${i+1}</div>
                    <div class="cand-info"><div class="cand-name">${cand.name}</div><div class="cand-party">${cand.party}</div></div>
                    <div class="cand-votes">${cand.votes.toLocaleString()}<br><span style="color:var(--muted);font-size:0.9em">${cand.pct}%</span></div>
                </div>
            `;
        });
    }
    
    const rspSection = c.rsp_2082 ? `
        <div class="rsp-box">
            <h4>🎯 RSP 2082 Candidate</h4>
            <p style="font-size:1.2em;font-weight:bold;margin-top:10px;">${c.rsp_2082}</p>
            ${c.rsp_2079 ? `<p style="color:var(--muted);margin-top:5px;">2079: ${c.rsp_2079} (${c.rsp_pct}%)</p>` : ''}
        </div>
    ` : c.rsp_2079 ? `
        <div class="rsp-box">
            <h4>🎯 RSP 2079 Performance</h4>
            <p><strong>Candidate:</strong> ${c.rsp_2079}</p>
            <p><strong>Vote Share:</strong> ${c.rsp_pct}%</p>
        </div>
    ` : '';
    
    document.getElementById('modal-body').innerHTML = `
        <h2>${c.id}</h2>
        <p class="sub">${c.province} Province • ${c.geo} Region</p>
        <div class="modal-stats">
            <div class="modal-stat" style="border:2px solid ${probColor}"><div class="val" style="color:${probColor}">${c.win_prob}%</div><div class="lbl">Win Probability</div></div>
            <div class="modal-stat"><div class="val">${c.rsp_pct}%</div><div class="lbl">RSP 2079</div></div>
            <div class="modal-stat"><div class="val">${c.margin.toLocaleString()}</div><div class="lbl">Margin</div></div>
        </div>
        <div class="modal-stats">
            <div class="modal-stat"><div class="val">${c.total.toLocaleString()}</div><div class="lbl">Total Votes</div></div>
            <div class="modal-stat"><div class="val">${c.hdi}</div><div class="lbl">HDI</div></div>
            <div class="modal-stat"><div class="val">${c.anti_estab}%</div><div class="lbl">Anti-Estab</div></div>
        </div>
        ${rspSection}
        <div class="section"><h4>📊 2079 Election Results</h4>${candHTML}</div>
    `;
    document.getElementById('modal').classList.add('active');
}

function closeModal() { document.getElementById('modal').classList.remove('active'); }
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeModal(); });

render();
    </script>
</body>
</html>'''

with open('RSP_Strategic_Analysis/RSP_ML_Dashboard.html', 'w', encoding='utf-8') as f:
    f.write(html)

print("   Created RSP_ML_Dashboard.html")

# =============================================================================
# 8. MODEL REPORT
# =============================================================================
report = f"""# RSP Win Probability Model Report

## Model Performance
- **Random Forest CV Accuracy:** {cross_val_score(rf, X_scaled, y_class, cv=5).mean():.1%}
- **Ensemble Method:** RF (40%) + Gradient Boosting (40%) + Logistic Regression (20%)

## Feature Importance (Top 5)
| Feature | Importance |
|---------|------------|
""" + '\n'.join([f"| {row['feature']} | {row['importance']:.3f} |" for _, row in feature_importance.head(5).iterrows()]) + """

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
"""

with open('RSP_Strategic_Analysis/model_report.md', 'w', encoding='utf-8') as f:
    f.write(report)

print("   Created model_report.md")

print("\n" + "="*80)
print("ML ANALYSIS COMPLETE")
print("="*80)
print(f"\nOutputs in RSP_Strategic_Analysis/:")
print("  • RSP_ML_Dashboard.html - Interactive dashboard")
print("  • constituency_features.csv - All 165 constituencies")
print("  • high_win_constituencies.csv")
print("  • competitive_constituencies.csv")
print("  • low_win_constituencies.csv")
print("  • model_report.md")
print("  • feature_importance.csv")

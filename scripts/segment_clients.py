import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from pathlib import Path
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'

trans = pd.read_csv(DATA_DIR / 'transactions.csv', sep=';')
users = pd.read_csv(DATA_DIR / 'users.csv', sep=';')
cats = pd.read_csv(DATA_DIR / 'categories.csv', sep=';')

trans['ts'] = pd.to_datetime(trans['ts'], format='%Y-%m-%d %H:%M', errors='coerce')
trans['month'] = trans['ts'].dt.to_period('M').astype(str)

eligible_cats = set(cats[cats['eligible'] == 1]['category_id'])

trans_2024 = trans[
    (trans['month'].str.startswith('2024')) &
    (trans['error'].isna()) &
    (trans['amount_rub'] > 0)
].copy()

client_agg = trans_2024.groupby('user_id').agg(
    total_spend_2024=('amount_rub', 'sum'),
    n_tx=('amount_rub', 'count'),
    n_categories=('category_id', 'nunique'),
    avg_check=('amount_rub', 'mean')
).reset_index()
client_agg['avg_monthly_spend'] = client_agg['total_spend_2024'] / 12

eligible_spend = trans_2024[trans_2024['category_id'].isin(eligible_cats)].groupby('user_id')['amount_rub'].sum()
client_agg = client_agg.merge(
    eligible_spend.reset_index().rename(columns={'amount_rub': 'eligible_spend'}),
    on='user_id', how='left'
)
client_agg['eligible_spend'] = client_agg['eligible_spend'].fillna(0)
client_agg['share_eligible'] = client_agg['eligible_spend'] / client_agg['total_spend_2024'].replace(0, np.nan)

users_clean = users[['user_id', 'segment', 'age_at_window_end', 'income_rub_year', 'num_cards', 'credit_score']].copy()
for col in ['age_at_window_end', 'income_rub_year', 'credit_score']:
    users_clean[col] = users_clean[col].fillna(users_clean[col].median())

df = client_agg.merge(users_clean, on='user_id', how='left')
df = df.fillna(0)

features = [
    'total_spend_2024', 'avg_monthly_spend', 'n_categories',
    'avg_check', 'n_tx', 'share_eligible',
    'income_rub_year', 'age_at_window_end', 'num_cards', 'credit_score'
]
X = df[features].copy()
for col in ['total_spend_2024', 'avg_monthly_spend', 'avg_check', 'n_tx', 'income_rub_year']:
    X[col] = np.log1p(X[col])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertias = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(2, 11), inertias, marker='o', linewidth=2)
plt.xlabel('k')
plt.ylabel('Inertia')
plt.title('Elbow method')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(DATA_DIR / 'elbow_method.png', dpi=150, bbox_inches='tight')
plt.close()

K = 5
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

segment_desc = df.groupby('cluster').agg({
    'user_id': 'count',
    'total_spend_2024': 'mean',
    'avg_monthly_spend': 'mean',
    'n_categories': 'mean',
    'avg_check': 'mean',
    'n_tx': 'mean',
    'share_eligible': 'mean',
    'income_rub_year': 'mean',
    'age_at_window_end': 'mean',
    'num_cards': 'mean',
    'credit_score': 'mean'
}).reset_index()

for col in ['total_spend_2024', 'avg_monthly_spend', 'avg_check', 'n_tx', 'income_rub_year']:
    segment_desc[col] = np.expm1(segment_desc[col])

segment_bank = df.groupby('cluster')['segment'].value_counts(normalize=True).unstack(fill_value=0)
segment_desc = segment_desc.merge(segment_bank.reset_index(), on='cluster')

def name_segment(row):
    if row['income_rub_year'] > 2_000_000 and row['avg_monthly_spend'] > 50_000:
        return 'Premium-активные'
    elif row['income_rub_year'] > 1_000_000 and row['avg_monthly_spend'] > 30_000:
        return 'Affluent-лояльные'
    elif row['avg_monthly_spend'] > 20_000:
        return 'Mass-тратящие'
    elif row['share_eligible'] > 0.7:
        return 'Целевые покупатели'
    else:
        return 'Mass-экономные'

segment_desc['segment_name'] = segment_desc.apply(name_segment, axis=1)

df[['user_id', 'cluster']].to_csv(DATA_DIR / 'client_segments.csv', index=False, sep=';')
segment_desc.to_csv(DATA_DIR / 'segment_descriptions.csv', index=False, sep=';')

trans_2025 = trans[
    (trans['month'].str.startswith('2025')) &
    (trans['error'].isna()) &
    (trans['amount_rub'] > 0) &
    (trans['category_id'].isin(eligible_cats))
].copy()

offers = pd.read_csv(DATA_DIR / 'offers_log.csv', sep=';')
offers_flag = offers[['user_id', 'month', 'category_id', 'rate_pct']].drop_duplicates()
offers_flag['treatment'] = 1

client_month_cat = (
    trans_2025
    .groupby(['user_id', 'month', 'category_id'])['amount_rub']
    .sum()
    .reset_index()
    .rename(columns={'amount_rub': 'spend'})
)

client_month_cat = client_month_cat.merge(
    offers_flag,
    on=['user_id', 'month', 'category_id'],
    how='left'
)
client_month_cat['treatment'] = client_month_cat['treatment'].fillna(0).astype(int)
client_month_cat = client_month_cat.merge(df[['user_id', 'cluster']], on='user_id', how='left')

uplift_seg_cat = (
    client_month_cat
    .groupby(['cluster', 'category_id', 'treatment'])['spend']
    .mean()
    .unstack()
    .rename(columns={0: 'control', 1: 'treatment'})
    .reset_index()
)
uplift_seg_cat['uplift_abs'] = uplift_seg_cat['treatment'] - uplift_seg_cat['control']
uplift_seg_cat['uplift_pct'] = uplift_seg_cat['uplift_abs'] / uplift_seg_cat['control'] * 100

uplift_seg_cat = uplift_seg_cat.merge(
    cats[['category_id', 'name', 'm_c', 'r_max_pct']],
    on='category_id'
)

avg_rate = (
    client_month_cat[client_month_cat['treatment'] == 1]
    .groupby(['cluster', 'category_id'])['rate_pct']
    .mean()
    .reset_index()
    .rename(columns={'rate_pct': 'avg_rate'})
)

uplift_seg_cat = uplift_seg_cat.merge(avg_rate, on=['cluster', 'category_id'], how='left')
uplift_seg_cat['avg_rate'] = uplift_seg_cat['avg_rate'].fillna(3)
uplift_seg_cat['cashback_cost'] = uplift_seg_cat['control'] * uplift_seg_cat['avg_rate'] / 100 * 3
uplift_seg_cat['bank_revenue'] = (uplift_seg_cat['control'] + uplift_seg_cat['uplift_abs']) * uplift_seg_cat['m_c'] * 3
uplift_seg_cat['bank_profit'] = uplift_seg_cat['bank_revenue'] - uplift_seg_cat['cashback_cost']
uplift_seg_cat['roi'] = uplift_seg_cat['bank_profit'] / uplift_seg_cat['cashback_cost'] * 100

uplift_seg_cat.to_csv(DATA_DIR / 'uplift_by_segment_category.csv', sep=';', index=False)

rate_grid = [1, 2, 3, 5, 7, 10]
submission_rows = []

for cluster_id in sorted(df['cluster'].unique()):
    top3 = (
        uplift_seg_cat[uplift_seg_cat['cluster'] == cluster_id]
        .sort_values('roi', ascending=False)
        .head(3)
    )
    top3 = top3[(top3['roi'] > 0) & (top3['uplift_pct'] > 0)]

    for _, row in top3.iterrows():
        valid_rates = [r for r in rate_grid if r <= row['r_max_pct']]
        if not valid_rates:
            continue
        rate = min(valid_rates, key=lambda x: abs(x - row['avg_rate']))

        for user_id in df[df['cluster'] == cluster_id]['user_id']:
            submission_rows.append({
                'user_id': user_id,
                'category_id': int(row['category_id']),
                'rate_pct': int(rate),
                'cluster': cluster_id
            })

submission = pd.DataFrame(submission_rows)
submission = submission.drop_duplicates(subset=['user_id', 'category_id'])

client_cat_count = submission.groupby('user_id').size()
if (client_cat_count > 3).any():
    submission = submission.merge(
        uplift_seg_cat[['cluster', 'category_id', 'roi']].rename(columns={'roi': 'cat_roi'}),
        left_on=['cluster', 'category_id'],
        right_on=['cluster', 'category_id'],
        how='left'
    )
    submission = submission.sort_values('cat_roi', ascending=False)
    submission = submission.groupby('user_id').head(3)
    submission = submission.drop(columns=['cat_roi'])

submission.to_csv(DATA_DIR / 'submission.csv', sep=';', index=False)

client_cat_spend = pd.read_csv(DATA_DIR / 'client_cat_spend_2024.csv', sep=';')
sub_with_spend = submission.merge(
    client_cat_spend[['user_id', 'category_id', 'mean_monthly']],
    on=['user_id', 'category_id'],
    how='left'
)
sub_with_spend['mean_monthly'] = sub_with_spend['mean_monthly'].fillna(0)
sub_with_spend['cost'] = sub_with_spend['mean_monthly'] * sub_with_spend['rate_pct'] / 100 * 3
total_cost = sub_with_spend['cost'].sum()

budget = float((DATA_DIR / 'budget.txt').read_text())

print(f"Submission: {len(submission)} строк, {submission['user_id'].nunique()} клиентов")
print(f"Бюджет: {budget:,.0f} руб. | Стоимость: {total_cost:,.0f} руб. | Использовано: {total_cost/budget*100:.1f}%")
if total_cost > budget:
    print(f"Превышение на {total_cost - budget:,.0f} руб.")
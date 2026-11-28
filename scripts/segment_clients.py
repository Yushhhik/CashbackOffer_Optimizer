import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
trans = pd.read_csv(DATA_DIR / 'transactions.csv', sep=';')
users = pd.read_csv(DATA_DIR / 'users.csv', sep=';')
cats = pd.read_csv(DATA_DIR / 'categories.csv', sep=';')
trans['ts'] = pd.to_datetime(trans['ts'], format='%Y-%m-%d %H:%M', errors='coerce')
trans['year'] = trans['ts'].dt.year
trans['month'] = trans['ts'].dt.month
trans_2024 = trans[
    (trans['year'] == 2024) &
    (trans['error'].isna()) &
    (trans['amount_rub'] > 0)
].copy()

eligible_cats = set(cats[cats['eligible'] == 1]['category_id'])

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
client_agg['share_eligible'] = client_agg['eligible_spend'] / client_agg['total_spend_2024']
users_clean = users[['user_id', 'segment', 'age_at_window_end', 'income_rub_year', 'num_cards', 'credit_score']].copy()
users_clean['age_at_window_end'] = users_clean['age_at_window_end'].fillna(users_clean['age_at_window_end'].median())
users_clean['income_rub_year'] = users_clean['income_rub_year'].fillna(users_clean['income_rub_year'].median())
users_clean['credit_score'] = users_clean['credit_score'].fillna(users_clean['credit_score'].median())

df = client_agg.merge(users_clean, on='user_id', how='left')
df = df.fillna(0)

print(f"Клиентов для сегментации: {len(df)}")
features = [
    'total_spend_2024', 'avg_monthly_spend', 'n_categories',
    'avg_check', 'n_tx', 'share_eligible',
    'income_rub_year', 'age_at_window_end', 'num_cards', 'credit_score'
]

X = df[features].copy()
X['total_spend_2024'] = np.log1p(X['total_spend_2024'])
X['avg_monthly_spend'] = np.log1p(X['avg_monthly_spend'])
X['avg_check'] = np.log1p(X['avg_check'])
X['n_tx'] = np.log1p(X['n_tx'])
X['income_rub_year'] = np.log1p(X['income_rub_year'])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
inertias = []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, marker='o', linewidth=2)
plt.xlabel('Число кластеров (k)')
plt.ylabel('Inertia (WCSS)')
plt.title('Метод локтя для выбора k')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(DATA_DIR / 'elbow_method.png', dpi=150, bbox_inches='tight')
plt.close()
K = 5
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)
print("Описание сегментов")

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

segment_desc['total_spend_2024'] = np.expm1(np.clip(segment_desc['total_spend_2024'], None, 500))
segment_desc['avg_monthly_spend'] = np.expm1(segment_desc['avg_monthly_spend'])
segment_desc['avg_check'] = np.expm1(segment_desc['avg_check'])
segment_desc['n_tx'] = np.expm1(segment_desc['n_tx'])
segment_desc['income_rub_year'] = np.expm1(segment_desc['income_rub_year'])

segment_bank = df.groupby('cluster')['segment'].value_counts(normalize=True).unstack(fill_value=0)
segment_desc = segment_desc.merge(segment_bank.reset_index(), on='cluster')

print(segment_desc.to_string(index=False))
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
print("\nНазвания сегментов:")
for _, row in segment_desc.iterrows():
    print(f"  Кластер {row['cluster']}: {row['segment_name']} ({row['user_id']} клиентов)")
df[['user_id', 'cluster']].to_csv(DATA_DIR / 'client_segments.csv', index=False, sep=';')
segment_desc.to_csv(DATA_DIR / 'segment_descriptions.csv', index=False, sep=';')
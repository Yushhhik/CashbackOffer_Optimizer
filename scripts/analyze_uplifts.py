import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
OUTPUT_DIR = DATA_DIR / 'uplift_results'
OUTPUT_DIR.mkdir(exist_ok=True)
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

trans = pd.read_csv(DATA_DIR / 'transactions.csv', sep=';')
offers = pd.read_csv(DATA_DIR / 'offers_log.csv', sep=';')
users = pd.read_csv(DATA_DIR / 'users.csv', sep=';')
cats = pd.read_csv(DATA_DIR / 'categories.csv', sep=';')

trans['ts'] = pd.to_datetime(trans['ts'], format='%Y-%m-%d %H:%M', errors='coerce')
trans['ym'] = trans['ts'].dt.to_period('M').astype(str)

trans_2025 = trans[
    (trans['ym'].str.startswith('2025')) &
    (trans['error'].isna()) &
    (trans['amount_rub'] > 0)
].copy()

eligible_cats = set(cats[cats['eligible'] == 1]['category_id'])
trans_2025 = trans_2025[trans_2025['category_id'].isin(eligible_cats)]

client_month_cat = (
    trans_2025
    .groupby(['user_id', 'ym', 'category_id'])['amount_rub']
    .sum()
    .reset_index()
    .rename(columns={'amount_rub': 'spend'})
)

offers_flag = offers[['user_id', 'month', 'category_id', 'rate_pct']].drop_duplicates()
offers_flag['treatment'] = 1

client_month_cat = client_month_cat.merge(
    offers_flag.rename(columns={'month': 'ym'}),
    on=['user_id', 'ym', 'category_id'],
    how='left'
)
client_month_cat['treatment'] = client_month_cat['treatment'].fillna(0).astype(int)

users_seg = users[['user_id', 'segment']].drop_duplicates()
client_month_cat = client_month_cat.merge(users_seg, on='user_id', how='left')
client_month_cat = client_month_cat.dropna(subset=['segment'])

print(f"Наблюдений: {len(client_month_cat):,} | "
      f"Treatment: {client_month_cat['treatment'].sum():,} | "
      f"Control: {(client_month_cat['treatment'] == 0).sum():,}")

uplift_by_cat = (
    client_month_cat
    .groupby(['category_id', 'treatment'])['spend']
    .agg(['mean', 'count'])
    .unstack()
)
uplift_by_cat.columns = ['control_avg', 'control_n', 'treatment_avg', 'treatment_n']
uplift_by_cat['uplift_abs'] = uplift_by_cat['treatment_avg'] - uplift_by_cat['control_avg']
uplift_by_cat['uplift_pct'] = uplift_by_cat['uplift_abs'] / uplift_by_cat['control_avg'] * 100
uplift_by_cat = uplift_by_cat.merge(cats[['category_id', 'name', 'm_c']], on='category_id')
uplift_by_cat = uplift_by_cat.sort_values('uplift_pct', ascending=False)

print("\nUplift по категориям")
cols = ['name', 'control_avg', 'treatment_avg', 'uplift_pct', 'm_c', 'control_n', 'treatment_n']
print(uplift_by_cat[cols].to_string())

treatment_only = client_month_cat[client_month_cat['treatment'] == 1].copy()

uplift_by_rate = (
    treatment_only
    .groupby('rate_pct')['spend']
    .mean()
    .reset_index()
    .rename(columns={'spend': 'treatment_avg_by_rate'})
)

control_avg = client_month_cat[client_month_cat['treatment'] == 0]['spend'].mean()
uplift_by_rate['control_avg'] = control_avg
uplift_by_rate['uplift_abs'] = uplift_by_rate['treatment_avg_by_rate'] - control_avg
uplift_by_rate['uplift_pct'] = uplift_by_rate['uplift_abs'] / control_avg * 100

print("\nUplift по ставкам")
print(uplift_by_rate.to_string(index=False))

uplift_by_segment = (
    client_month_cat
    .groupby(['segment', 'treatment'])['spend']
    .agg(['mean', 'count'])
    .unstack()
)
uplift_by_segment.columns = ['control_avg', 'control_n', 'treatment_avg', 'treatment_n']
uplift_by_segment['uplift_abs'] = uplift_by_segment['treatment_avg'] - uplift_by_segment['control_avg']
uplift_by_segment['uplift_pct'] = uplift_by_segment['uplift_abs'] / uplift_by_segment['control_avg'] * 100

print("\nUplift по сегментам")
print(uplift_by_segment.to_string())

avg_rate_by_cat = (
    treatment_only
    .groupby('category_id')['rate_pct']
    .mean()
    .reset_index()
    .rename(columns={'rate_pct': 'avg_rate'})
)

uplift_by_cat = uplift_by_cat.merge(avg_rate_by_cat, on='category_id', how='left')
uplift_by_cat['cashback_cost'] = uplift_by_cat['control_avg'] * uplift_by_cat['avg_rate'] / 100
uplift_by_cat['total_spend'] = uplift_by_cat['control_avg'] + uplift_by_cat['uplift_abs']
uplift_by_cat['bank_revenue'] = uplift_by_cat['total_spend'] * uplift_by_cat['m_c']
uplift_by_cat['bank_profit'] = uplift_by_cat['bank_revenue'] - uplift_by_cat['cashback_cost']
uplift_by_cat['roi'] = uplift_by_cat['bank_profit'] / uplift_by_cat['cashback_cost'] * 100
uplift_by_cat = uplift_by_cat.sort_values('roi', ascending=False)

print("\nЭкономика по категориям")
cols_econ = ['name', 'control_avg', 'uplift_abs', 'avg_rate', 'cashback_cost', 'bank_profit', 'roi']
print(uplift_by_cat[cols_econ].to_string())

fig, ax = plt.subplots(figsize=(14, 8))
uplift_sorted = uplift_by_cat.sort_values('uplift_pct', ascending=True)
colors = ['green' if x > 0 else 'red' for x in uplift_sorted['uplift_pct']]
ax.barh(uplift_sorted['name'], uplift_sorted['uplift_pct'], color=colors, alpha=0.7)
ax.set_xlabel('Uplift, %')
ax.set_title('Прирост оборота от кешбэка по категориям')
ax.axvline(0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'uplift_by_category.png', dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(uplift_by_rate['rate_pct'], uplift_by_rate['uplift_pct'], marker='o', linewidth=2, color='coral', markersize=8)
ax.set_xlabel('Ставка кешбэка, %')
ax.set_ylabel('Uplift, %')
ax.set_title('Зависимость прироста оборота от ставки')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'uplift_by_rate.png', dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(14, 8))
roi_sorted = uplift_by_cat.sort_values('roi', ascending=True)
colors_roi = ['red' if x < 0 else 'green' for x in roi_sorted['roi']]
ax.barh(roi_sorted['name'], roi_sorted['roi'], color=colors_roi, alpha=0.7)
ax.set_xlabel('ROI, %')
ax.set_title('Рентабельность кешбэка по категориям')
ax.axvline(0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'roi_by_category.png', dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))
segments = uplift_by_segment.index
uplift_pcts = uplift_by_segment['uplift_pct']
colors_seg = ['green' if x > 0 else 'red' for x in uplift_pcts]
ax.bar(segments, uplift_pcts, color=colors_seg, alpha=0.7)
ax.set_xlabel('Сегмент')
ax.set_ylabel('Uplift, %')
ax.set_title('Прирост оборота по сегментам клиентов')
ax.axhline(0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'uplift_by_segment.png', dpi=150, bbox_inches='tight')
plt.close()

uplift_by_cat.to_csv(OUTPUT_DIR / 'uplift_by_category.csv', sep=';', index=False)
uplift_by_rate.to_csv(OUTPUT_DIR / 'uplift_by_rate.csv', sep=';', index=False)
uplift_by_segment.to_csv(OUTPUT_DIR / 'uplift_by_segment.csv', sep=';', index=False)
uplift_by_cat[cols_econ].to_csv(OUTPUT_DIR / 'economics_by_category.csv', sep=';', index=False)

print(f"Топ-3 по uplift: {', '.join(uplift_by_cat.head(3)['name'])}")
print(f"Топ-3 по ROI: {', '.join(uplift_by_cat.sort_values('roi', ascending=False).head(3)['name'])}")
neg_roi = uplift_by_cat[uplift_by_cat['roi'] < 0]['name'].tolist()
print(f"Категории с отрицательным ROI ({len(neg_roi)}): {', '.join(neg_roi[:5])}{'...' if len(neg_roi) > 5 else ''}")
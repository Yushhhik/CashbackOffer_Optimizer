import pandas as pd
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
trans = pd.read_csv(DATA_DIR / 'transactions.csv', sep=';')
cats = pd.read_csv(DATA_DIR / 'categories.csv', sep=';')
eligible_cats = set(cats[cats['eligible'] == 1]['category_id'])
trans['ts'] = pd.to_datetime(trans['ts'], format='%Y-%m-%d %H:%M', errors='coerce')
trans = trans[trans['error'].isna()]
trans_2024 = trans[trans['ts'].dt.year == 2024]
trans_pos = trans_2024[trans_2024['amount_rub'] > 0]
trans_eligible = trans_pos[trans_pos['category_id'].isin(eligible_cats)]
total_spend_2024 = trans_eligible['amount_rub'].sum()
base_monthly = total_spend_2024 / 12
budget_share = 0.0025
budget_quarter = budget_share * base_monthly * 3
(DATA_DIR / 'budget.txt').write_text(f"{budget_quarter}")
client_cat_spend = (
    trans_eligible
    .groupby(['user_id', 'category_id'])['amount_rub']
    .sum()
    .reset_index()
)
client_cat_spend['mean_monthly'] = client_cat_spend['amount_rub'] / 12
client_cat_spend.to_csv(DATA_DIR / 'client_cat_spend_2024.csv', index=False, sep=';')
print(f"Бюджет на квартал: {budget_quarter:,.2f} руб.")
print(f"Файлы сохранены: data/budget.txt, data/client_cat_spend_2024.csv")
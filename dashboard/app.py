from __future__ import annotations

from pathlib import Path
import io
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RAW = DATA / 'raw'
PROCESSED = DATA / 'processed'
OUTPUT = ROOT / 'output'
STRATEGIES = {
    'balanced': 'Balanced — банковские сегменты',
    'bank_score': 'Bank Score — банковские сегменты',
    'uplift_balanced': 'Uplift Balanced — 8 собственных сегментов',
    'max_score': 'Max Score — 10 собственных сегментов',
    'max_profit': 'Max Profit — 10 собственных сегментов',
}
MODELS = {
    'S-Learner V2 (итоговая)': 'uplift_final',
    'S-Learner V1': 'uplift',
    'T-Learner': 'uplift_tlearner',
    'Residual Learner': 'uplift_residual',
    'X-Learner': 'uplift_xlearner',
    'CatBoost': 'uplift_catboost',
    'S-Learner V3': 'uplift_v3',
    'V3-A': 'uplift_v3_a',
    'V3-B': 'uplift_v3_b',
    'V3-C': 'uplift_v3_c',
}
KEYS = ['user_id', 'category_id', 'rate_pct']
PALETTE = ['#E9A6BF', '#F3D98B', '#A5B4C5', '#9BCBB0', '#C8B4DB', '#F2C6A8', '#7AA9C7', '#B7A07C', '#B48C9E', '#8FABA5']
TEXT = '#59434B'
POSITIVE = '#75B39A'
NEGATIVE = '#D78A9F'

st.set_page_config(page_title='Cashback Offer Optimizer | BI', page_icon='💳', layout='wide')
st.markdown('''<style>
.stApp {background:#fff;color:#59434B;}
[data-testid="stHeader"] {background:#fff;}
h1,h2,h3,h4 {color:#59434B!important;}
h1 {border-bottom:2px solid #E9A6BF;padding-bottom:8px;}
section[data-testid="stSidebar"] {background:#F4F4F5;border-right:1px solid #C9CDD2;}
div[data-testid="stMetric"] {background:#FAF6F8;border:1px solid #E9A6BF;border-radius:14px;padding:12px 16px;min-width:0;}
div[data-testid="stMetricValue"] {font-size:clamp(1.1rem,2vw,1.9rem)!important;white-space:normal!important;overflow-wrap:anywhere!important;color:#59434B!important;}
.stButton > button,.stDownloadButton > button {background:#E9A6BF;color:#59434B;border-radius:10px;border:1px solid #E9A6BF;}
.stButton > button:hover,.stDownloadButton > button:hover {background:#F3D98B;color:#59434B;}
div[data-testid="stDataFrame"] {border:1px solid #E9A6BF;border-radius:10px;}
</style>''', unsafe_allow_html=True)


def money(v):
    try:
        return f'{float(v):,.2f} ₽'.replace(',', ' ') if pd.notna(v) else '—'
    except (TypeError, ValueError):
        return '—'


def number(v):
    try:
        return f'{float(v):,.0f}'.replace(',', ' ') if pd.notna(v) else '—'
    except (TypeError, ValueError):
        return '—'


def percent(v):
    try:
        return f'{float(v):.2f}%' if pd.notna(v) else '—'
    except (TypeError, ValueError):
        return '—'


def value(v):
    try:
        return float(v) if v is not None else np.nan
    except (TypeError, ValueError):
        return np.nan


def rel(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def present(df, *cols):
    return not df.empty and set(cols).issubset(df.columns)


def normalize(df):
    df = df.copy()
    df.columns = [str(c).strip().replace('\ufeff', '') for c in df.columns]
    aliases = {'user_id': ['client_id'], 'category_id': ['cat_id'], 'rate_pct': ['cashback_rate', 'rate'], 'category_name': ['name'], 'monthly_base': ['monthly_base_2024', 'monthly_base_2024_rub', 'baseline_monthly'], 'cate_pred': ['cate', 'uplift_pred']}
    for target, sources in aliases.items():
        if target not in df:
            for source in sources:
                if source in df:
                    df = df.rename(columns={source: target})
                    break
    for col in ['user_id','category_id','rate_pct','monthly_base','cate_pred','pred_spend_without_offer','m_c','r_max_pct','eligible']:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


@st.cache_data(show_spinner=False)
def cached_table(path, modified):
    p = Path(path)
    if p.suffix in ('.parquet', '.pq'):
        return pd.read_parquet(p)
    return pd.read_csv(p, sep=None, engine='python', encoding='utf-8-sig')


def read(*paths, normalize_data=True):
    for p in paths:
        if p.is_file():
            try:
                df = cached_table(str(p), p.stat().st_mtime_ns)
                return normalize(df) if normalize_data else df.copy()
            except Exception as e:
                st.warning(f'Не удалось прочитать {rel(p)}: {e}')
    return pd.DataFrame()


def json_file(path):
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding='utf-8-sig'))
        return obj if isinstance(obj, dict) else {}
    except Exception as e:
        st.warning(f'Не удалось прочитать {rel(path)}: {e}')
        return {}


def table(df, label='Таблица', key=None, limit=2000):
    if df.empty:
        st.info(f'{label}: нет данных для текущего выбора.')
        return
    st.caption(f'{label} · {number(len(df))} строк' + (f' · показаны первые {number(limit)}' if len(df)>limit else ''))
    st.dataframe(df.head(limit), hide_index=True, width='stretch')
    if key:
        st.download_button(f'Скачать: {label}', df.to_csv(index=False,sep=';').encode('utf-8-sig'), file_name=f'{key}.csv', mime='text/csv', key=f'download_{key}')


def plot(fig):
    fig.update_layout(paper_bgcolor='#FFFFFF',plot_bgcolor='#FFFFFF',font=dict(color=TEXT),colorway=PALETTE,margin=dict(l=20,r=20,t=55,b=25))
    fig.update_xaxes(gridcolor='#F2E9EC')
    fig.update_yaxes(gridcolor='#F2E9EC')
    st.plotly_chart(fig, width='stretch')


def bar(df, x, y, title, color=None, horizontal=False):
    if not present(df,x,y):
        return
    d = df.dropna(subset=[x,y]).copy()
    if d.empty:
        return
    if horizontal:
        d = d.sort_values(x)
    fig = px.bar(d, x=x, y=y, color=color if color in d.columns else None, orientation='h' if horizontal else 'v', title=title,color_discrete_sequence=PALETTE, barmode='group')
    if color is None:
        vals = pd.to_numeric(d[x if horizontal else y], errors='coerce')
        if vals.notna().all():
            fig.update_traces(marker_color=[POSITIVE if v >= 0 else NEGATIVE for v in vals])
    plot(fig)


def metric_row(items):
    for col,(label,val) in zip(st.columns(len(items)),items):
        col.metric(label,val)


def segment_col(df):
    if 'segment' in df.columns:
        return df['segment'].astype('string')
    if 'segment_id' in df.columns:
        return df['segment_id'].astype('string')
    return pd.Series(pd.NA,index=df.index,dtype='string')


def assignment_table(df):
    if not present(df,'user_id') or not any(c in df for c in ['segment','segment_id']):
        return pd.DataFrame(columns=['user_id','segment'])
    return df[['user_id']].assign(segment=segment_col(df))


def category_labels(df, categories):
    if not present(df,'category_id'):
        return df.copy()
    out = df.copy()
    if present(categories,'category_id','category_name'):
        names = categories.drop_duplicates('category_id').set_index('category_id')['category_name']
        out['category_name'] = out['category_id'].map(names).fillna(out['category_id'].astype(str))
    elif 'category_name' not in out:
        out['category_name'] = out['category_id'].astype(str)
    return out


def enrich(df, categories, assignment):
    out = category_labels(df,categories)
    if present(out,'user_id') and present(assignment,'user_id','segment'):
        out = out.drop(columns=['segment','segment_id'],errors='ignore').merge(assignment.drop_duplicates('user_id'),on='user_id',how='left')
    return out


def economics(submission, uplift, base, categories, assignment, months, score_weight):
    if not present(submission,*KEYS):
        return pd.DataFrame()
    out = enrich(submission[KEYS],categories,assignment)
    if present(base,'user_id','category_id','monthly_base'):
        out = out.merge(base[['user_id','category_id','monthly_base']].drop_duplicates(['user_id','category_id']),on=['user_id','category_id'],how='left')
        out['monthly_base'] = out['monthly_base'].fillna(0)
    else:
        out['monthly_base'] = np.nan
    out['budget_cost'] = months * out['monthly_base'] * out['rate_pct']/100
    if present(uplift,*KEYS,'cate_pred','pred_spend_without_offer'):
        preds = uplift[KEYS+['cate_pred','pred_spend_without_offer']].drop_duplicates(KEYS)
        out = out.merge(preds,on=KEYS,how='left')
    else:
        out['cate_pred'] = np.nan
        out['pred_spend_without_offer'] = np.nan
    if present(categories,'category_id','m_c'):
        out = out.merge(categories[['category_id','m_c']].drop_duplicates('category_id'),on='category_id',how='left')
    else:
        out['m_c'] = np.nan
    out['pred_spend_with_offer'] = (out['pred_spend_without_offer']+out['cate_pred']).clip(lower=0)
    out['incremental_turnover'] = months*out['cate_pred']
    out['expected_cashback'] = months*out['pred_spend_with_offer']*out['rate_pct']/100
    out['expected_incremental_margin'] = out['incremental_turnover']*out['m_c']
    out['expected_profit'] = out['expected_incremental_margin']-out['expected_cashback']
    out['expected_score'] = out['expected_incremental_margin']-score_weight*out['expected_cashback']
    out['uplift_pct'] = 100*out['cate_pred']/out['pred_spend_without_offer'].replace(0,np.nan)
    return out


def aggregate_economics(df, group):
    cols = ['budget_cost','incremental_turnover','expected_cashback','expected_incremental_margin','expected_profit','expected_score']
    if not present(df,*group,'user_id',*cols):
        return pd.DataFrame()
    result = df.groupby(group,dropna=False)[cols].sum(min_count=1).reset_index()
    counts = df.groupby(group,dropna=False)['user_id'].nunique().reset_index(name='clients')
    return result.merge(counts,on=group,how='left')


rules = json_file(RAW/'offer_rules.json') or json_file(DATA/'offer_rules.json')
months = int(rules.get('evaluation_horizon_months',3))
allowed_rates = sorted(rules.get('rate_grid_pct',[1,2,3,5,7,10]))
users = read(RAW/'users.csv',DATA/'users.csv')
categories = read(RAW/'categories.csv',DATA/'categories.csv',PROCESSED/'categories.parquet')
base = read(PROCESSED/'monthly_base.parquet',PROCESSED/'monthly_base.csv')
budget_data = read(PROCESSED/'budget.parquet',PROCESSED/'budget.csv')
offers_log = read(RAW/'offers_log.csv',DATA/'offers_log.csv')
if 'month' not in offers_log and 'month_index' in offers_log:
    offers_log['month'] = pd.to_numeric(offers_log['month_index'],errors='coerce').map(lambda x: str(pd.Period('2024-01',freq='M')+int(x)-1) if pd.notna(x) else None)
final_uplift = read(PROCESSED/'uplift_final.parquet',PROCESSED/'uplift_v2.parquet',PROCESSED/'uplift_final.csv',PROCESSED/'uplift_v2.csv')
reports = {k:json_file(OUTPUT/'strategies'/k/'report.json') for k in STRATEGIES}
latest_report = json_file(OUTPUT/'report.json')
strategy_rows = []
for key,report in reports.items():
    if report:
        strategy_rows.append({'strategy':key,'segments':report.get('segments'),'users':report.get('users'),'rows':report.get('rows'),'budget':report.get('budget'),'budget_cost':report.get('actual_cost'),'budget_utilization_pct':100*value(report.get('budget_utilization')),'predicted_turnover':report.get('expected_incremental_turnover'),'predicted_cashback':report.get('expected_cashback'),'predicted_profit':report.get('expected_profit'),'predicted_score':report.get('expected_score'),'cashback_weight':report.get('cashback_weight')})
strategy_comparison = pd.DataFrame(strategy_rows)
with st.sidebar:
    st.title('💳 Cashback BI')
    page = st.radio('Раздел',['Overview','Segments & Offers','Uplift Analytics','ML Models & Features','Optimization & Economics','Experiments & Backtest','Data & Downloads'])
    strategy = st.selectbox('Стратегия',list(STRATEGIES)+['latest'],format_func=lambda x: STRATEGIES.get(x,'Последний запуск (output/)'))
    st.caption('Сравнение стратегий использует сохранённые отчёты. Фильтры ниже применяются к детальным данным выбранной стратегии.')
    if st.button('Обновить данные'):
        st.cache_data.clear()
        st.rerun()
    with st.expander('Загрузить артефакты вручную'):
        uploaded = st.file_uploader('CSV / Parquet / JSON для выбранной стратегии',type=['csv','parquet','pq','json'],accept_multiple_files=True,key=f'upload_{strategy}')

folder = OUTPUT if strategy == 'latest' else OUTPUT/'strategies'/strategy
report = latest_report if strategy == 'latest' else reports[strategy]
submission = read(folder/'submission.csv',folder/'submission.parquet')
assignment = assignment_table(read(folder/'assignment.parquet',folder/'assignment.csv'))
if assignment.empty and strategy != 'latest':
    assignment = assignment_table(read(PROCESSED/'final_segments'/f'{strategy}.parquet',PROCESSED/'final_segments'/f'{strategy}.csv'))
if assignment.empty and strategy == 'latest' and report.get('assignment'):
    p = PROCESSED/str(report['assignment'])
    assignment = assignment_table(read(p))
if assignment.empty and (strategy in ['balanced','bank_score'] or (strategy=='latest' and report.get('assignment')=='eligibility.parquet')):
    assignment = assignment_table(read(PROCESSED/'eligibility.parquet',PROCESSED/'eligibility.csv'))
    if assignment.empty:
        assignment = assignment_table(users)
for f in uploaded or []:
    try:
        stem=Path(f.name).stem
        if f.name.endswith('.json'):
            if stem=='report':
                report=json.loads(f.getvalue().decode('utf-8-sig'))
            continue
        df=normalize(pd.read_parquet(io.BytesIO(f.getvalue())) if f.name.endswith(('.parquet','.pq')) else pd.read_csv(io.BytesIO(f.getvalue()),sep=None,engine='python',encoding='utf-8-sig'))
        if stem=='submission': submission=df
        elif stem=='assignment': assignment=assignment_table(df)
        elif stem=='users': users=df
        elif stem=='categories': categories=df
        elif stem=='monthly_base': base=df
        elif stem=='budget': budget_data=df
        elif stem in ['uplift_final','uplift_v2']: final_uplift=df
        elif stem=='offers_log': offers_log=df
        else: st.sidebar.caption(f'{f.name}: для экспериментальных таблиц используйте каталог Data & Downloads.')
    except Exception as e:
        st.sidebar.error(f'{f.name}: {e}')
if present(submission,*KEYS):
    submission=submission[KEYS].copy()
else:
    submission=pd.DataFrame(columns=KEYS)
if assignment.empty and strategy in ['balanced','bank_score']:
    assignment=assignment_table(users)
score_weight=value(report.get('score_weight',1-float(rules.get('lambda_client_value_weight',.3))))
if not np.isfinite(score_weight): score_weight=.7
model_file=Path(str(report.get('model','uplift_final.parquet'))).name
campaign_uplift=final_uplift if model_file in ['uplift_final.parquet','uplift_v2.parquet'] else read(PROCESSED/model_file,PROCESSED/Path(model_file).with_suffix('.csv'))
category_map = categories.drop_duplicates('category_id').set_index('category_id')['category_name'].to_dict() if present(categories,'category_id','category_name') else {}
seg_options=sorted(assignment['segment'].dropna().astype(str).unique().tolist()) if present(assignment,'segment') else []
cat_options=sorted(categories['category_id'].dropna().astype(int).unique().tolist()) if present(categories,'category_id') else sorted(submission['category_id'].dropna().astype(int).unique().tolist())
with st.sidebar:
    st.divider()
    selected_segments=st.multiselect('Сегменты',seg_options,default=seg_options,key=f'seg_{strategy}')
    selected_categories=st.multiselect('Категории',cat_options,default=cat_options,format_func=lambda c:f'{c} · {category_map.get(c,c)}')
    selected_rates=st.multiselect('Кешбэк, %',allowed_rates,default=allowed_rates)
    month_options=sorted(offers_log['month'].dropna().astype(str).str[:7].unique().tolist()) if present(offers_log,'month') else []
    selected_months=st.multiselect('Месяцы исторических кампаний',month_options,default=month_options)
    st.caption('Итоговые прогнозы относятся ко всему кварталу Q4 2025 и не делятся фильтром месяцев.')


def filtered(df, rates=True, history=False):
    out=df.copy()
    if 'segment' in out and seg_options:
        out=out[out['segment'].astype(str).isin(selected_segments)]
    if 'category_id' in out and cat_options:
        out=out[out['category_id'].isin(selected_categories)]
    if rates and 'rate_pct' in out:
        out=out[out['rate_pct'].isin(selected_rates)]
    if history and 'month' in out:
        out=out[out['month'].astype(str).str[:7].isin(selected_months)]
    return out


budget=value(report.get('budget'))
if not np.isfinite(budget) and present(budget_data,'quarterly_budget'):
    budget=value(budget_data.iloc[0]['quarterly_budget'])
if not np.isfinite(budget) and present(base,'monthly_base'):
    budget=base['monthly_base'].sum()*months*float(rules.get('budget_share_of_organic_spend',.0025))
econ=economics(submission,campaign_uplift,base,categories,assignment,months,score_weight)
view=filtered(econ)
base_view=filtered(enrich(base,categories,assignment),rates=False)
history_view=filtered(enrich(offers_log,categories,assignment),history=True)
segment_offers=normalize(pd.DataFrame(report.get('segment_offers',[])))
segment_offers=category_labels(segment_offers,categories)
if not segment_offers.empty and 'segment' not in segment_offers and 'segment_id' in segment_offers:
    segment_offers['segment']=segment_offers['segment_id'].astype(str)


def campaign_metrics():
    st.caption('Показатели всего квартала из report.json; фильтры не изменяют глобальный бюджет и Score.')
    metric_row([('Бюджет',money(budget)),('Номинальная стоимость',money(report.get('actual_cost'))),('Использование бюджета',percent(100*value(report.get('budget_utilization')))),('Клиентов',number(report.get('users')))])
    metric_row([('Дополнительный оборот',money(report.get('expected_incremental_turnover'))),('Прогнозный кешбэк',money(report.get('expected_cashback'))),('Прогнозная прибыль',money(report.get('expected_profit'))),('Прогнозный Score',money(report.get('expected_score')))])


def validation():
    if submission.empty:
        st.info('Нет submission для проверки.')
        return
    problems=[]
    checks_missing=[]
    if submission[KEYS].isna().any().any(): problems.append('Есть пустые или некорректные значения в submission.')
    if submission.duplicated(['user_id','category_id']).any(): problems.append('Повторяются пары клиент–категория.')
    if (submission.groupby('user_id').size()>int(rules.get('max_categories_per_client_month',3))).any(): problems.append('Более трёх категорий у клиента.')
    if not submission['rate_pct'].isin(allowed_rates).all(): problems.append('Недопустимые ставки.')
    if len(submission)<300: problems.append('Меньше 300 строк (внутренний минимум проекта).')
    if present(users,'user_id'):
        if not submission['user_id'].isin(users['user_id']).all(): problems.append('Неизвестные клиенты.')
    else: checks_missing.append('Справочник клиентов')
    if present(categories,'category_id','eligible','r_max_pct'):
        c=submission.merge(categories[['category_id','eligible','r_max_pct']].drop_duplicates('category_id'),on='category_id',how='left')
        if (c['eligible']!=1).any(): problems.append('Неизвестные или запрещённые категории.')
        if c['r_max_pct'].isna().any() or (c['rate_pct']>c['r_max_pct']).any(): problems.append('Ставки выше лимита категории или отсутствует лимит.')
    else: checks_missing.append('Справочник категорий')
    if present(assignment,'user_id','segment'):
        if assignment['user_id'].duplicated().any() or assignment['segment'].isna().any(): problems.append('Некорректное распределение по сегментам.')
        if present(users,'user_id') and set(assignment['user_id'])!=set(users['user_id']): problems.append('Сегментация не покрывает исходный список клиентов.')
        if not submission['user_id'].isin(assignment['user_id']).all(): problems.append('Не у всех назначений есть сегмент.')
        bundles={uid:tuple(sorted(zip(g['category_id'],g['rate_pct']))) for uid,g in submission.groupby('user_id')}
        a=assignment.copy(); a['bundle']=a['user_id'].map(lambda uid:bundles.get(uid,()))
        if (a.groupby('segment')['bundle'].nunique()>1).any(): problems.append('Внутри сегмента есть разные пакеты предложений.')
    else: checks_missing.append('Сегментация')
    cost=econ['budget_cost'].sum(min_count=1) if 'budget_cost' in econ else np.nan
    if np.isfinite(cost) and np.isfinite(budget):
        if cost>budget+1e-6: problems.append('Превышен номинальный бюджет.')
        if report and np.isfinite(value(report.get('actual_cost'))) and not np.isclose(cost,value(report['actual_cost']),atol=.02,rtol=1e-8): problems.append('Номинальная стоимость не совпадает с report.json.')
    else: checks_missing.append('Бюджет или база')
    if problems:
        for problem in problems: st.error(problem)
    elif checks_missing: st.warning('Доступные проверки пройдены, не проверено: '+', '.join(checks_missing))
    else: st.success('Доступные проверки полного submission пройдены: ставки, категории, одинаковые пакеты сегмента и бюджет.')
    st.caption('Проверки выполняются на полном submission, независимо от фильтров. Официальная проверка выполняется check_submission.py. Отрицательная прогнозная прибыль не является нарушением формата.')


st.title('Cashback Offer Optimizer')
st.caption('Uplift Modeling · K-Means · MILP · Pareto | прогноз на октябрь — декабрь 2025')
st.subheader(STRATEGIES.get(strategy,'Последний запуск'))
if not report:
    st.warning(f'Нет отчёта {rel(folder/"report.json")}. Запустите выбранную стратегию или загрузите её артефакты. Показатели других стратегий не подставляются.')
if assignment.empty:
    st.warning('Нет файла назначения сегментов для выбранной стратегии. Банковские сегменты не подставляются вместо собственных кластеров.')

if page=='Overview':
    campaign_metrics()
    st.divider()
    st.markdown('### Сравнение пяти стратегий')
    if not strategy_comparison.empty:
        bar(strategy_comparison,'strategy','predicted_score','Прогнозный Score по стратегиям')
        bar(strategy_comparison,'strategy','predicted_profit','Прогнозная прибыль по стратегиям')
        bar(strategy_comparison,'strategy','budget_utilization_pct','Доля использования бюджета, %')
        table(strategy_comparison,'Итоговые стратегии','all_strategies')
        missing=[k for k in STRATEGIES if not reports[k]]
        if missing: st.info('Не найдены архивы стратегий: '+', '.join(missing))
    else: st.info('Ожидаются output/strategies/<strategy>/report.json.')
    st.markdown('### Распределение выбранных предложений')
    by_cat=aggregate_economics(view,['category_name'])
    bar(by_cat,'budget_cost','category_name','Номинальный бюджет по категориям',horizontal=True)
    bar(by_cat,'expected_profit','category_name','Прогнозная прибыль по категориям',horizontal=True)
    st.markdown('### Историческая база')
    metric_row([('Клиенты',number(users['user_id'].nunique()) if 'user_id' in users else '—'),('Категории',number(categories['category_id'].nunique()) if 'category_id' in categories else '—'),('База в месяц (фильтр)',money(base_view['monthly_base'].sum(min_count=1)) if 'monthly_base' in base_view else '—'),('Исторические назначения (фильтр)',number(len(history_view)))])
    st.caption('Бюджет считается только для выбранных предложений, а не как сумма стоимости всех возможных ставок.')

elif page=='Segments & Offers':
    st.markdown('### Профили сегментов')
    if present(assignment,'segment','user_id'):
        a=filtered(assignment,rates=False)
        profiles=a.groupby('segment',as_index=False).agg(clients=('user_id','nunique'))
        profiles['share_pct']=profiles['clients']/max(assignment['user_id'].nunique(),1)*100
        if present(base_view,'segment','monthly_base'):
            profiles=profiles.merge(base_view.groupby('segment',as_index=False)['monthly_base'].sum(),on='segment',how='left')
            profiles['monthly_base_per_client']=profiles['monthly_base']/profiles['clients']
        if present(history_view,'segment','user_id'):
            h=history_view.groupby('segment',as_index=False).agg(historical_offers=('user_id','size'),historical_clients=('user_id','nunique'))
            profiles=profiles.merge(h,on='segment',how='left')
        bar(profiles,'clients','segment','Количество клиентов в сегментах',horizontal=True)
        table(profiles,'Профили сегментов','segment_profiles')
        beh=read(PROCESSED/'segmentation_behavioral.parquet',PROCESSED/'segmentation_behavioral.csv')
        if present(beh,'user_id'):
            beh=enrich(beh,categories,assignment)
            beh=filtered(beh,rates=False)
            if not beh.empty and 'segment' in beh:
                features=[c for c in beh.select_dtypes(include='number').columns if c!='user_id' and beh[c].nunique()>1]
                if features:
                    feature=st.selectbox('Поведенческий признак (в масштабе исходного артефакта)',features)
                    prof=beh.groupby('segment',as_index=False)[feature].mean()
                    bar(prof,'segment',feature,'Среднее значение признака')
                    with st.expander('Все средние поведенческие признаки'):
                        table(beh.groupby('segment')[features].mean().reset_index(),'Поведенческие различия','behavior_profiles')
    st.markdown('### Одинаковые предложения внутри сегментов')
    sv=filtered(segment_offers)
    if sv.empty and present(view,'segment','category_id','rate_pct'):
        sv=aggregate_economics(view,['segment','category_id','category_name','rate_pct'])
    if present(sv,'segment','category_name','rate_pct'):
        matrix=sv.pivot_table(index='segment',columns='category_name',values='rate_pct',aggfunc='first')
        if not matrix.empty:
            plot(go.Figure(go.Heatmap(z=matrix.to_numpy(),x=matrix.columns.tolist(),y=matrix.index.tolist(),colorscale=[[0,'#F3D98B'],[1,'#E9A6BF']],text=matrix.fillna('').astype(str).to_numpy(),texttemplate='%{text}',colorbar=dict(title='%'))))
    table(sv,'Пакеты категорий и ставок','segment_offers')
    if not view.empty:
        counts=view.groupby('rate_pct',as_index=False).size()
        bar(counts,'rate_pct','size','Количество назначений по ставкам')
    st.markdown('### Итоговый submission')
    validation()
    if not submission.empty:
        st.download_button('Скачать ПОЛНЫЙ submission.csv для сдачи',submission[KEYS].to_csv(index=False,sep=';').encode('utf-8'),'submission.csv','text/csv',key='full_submission')
    table(view,'Детализация предложений с фильтрами','filtered_offers')
    if not history_view.empty:
        st.markdown('### История назначений')
        if 'month' in history_view:
            bar(history_view.groupby('month',as_index=False).size(),'month','size','Исторические предложения по месяцам')
        table(history_view,'История предложений','history')

elif page=='Uplift Analytics':
    st.markdown('### Прогнозы реакции на кешбэк')
    available={label:stem for label,stem in MODELS.items() if (PROCESSED/f'{stem}.parquet').is_file() or (PROCESSED/f'{stem}.csv').is_file() or (stem=='uplift_final' and not final_uplift.empty)}
    if available:
        chosen=st.selectbox('Модель для анализа кандидатов',list(available))
        stem=available[chosen]
        u=final_uplift if stem=='uplift_final' else read(PROCESSED/f'{stem}.parquet',PROCESSED/f'{stem}.csv')
        u=filtered(enrich(u,categories,assignment))
        if present(u,'cate_pred','pred_spend_without_offer','rate_pct','category_name'):
            u['pred_spend_with_offer']=(u['pred_spend_without_offer']+u['cate_pred']).clip(lower=0)
            metric_row([('Кандидатов',number(len(u))),('Средний CATE / месяц',money(u['cate_pred'].mean())),('Медианный CATE / месяц',money(u['cate_pred'].median())),('Положительный CATE',percent(100*(u['cate_pred']>0).mean()))])
            for group,title in [('category_name','Категории'),('rate_pct','Ставки'),('segment','Сегменты')]:
                if group not in u: continue
                g=u.groupby(group,as_index=False,dropna=False).agg(cate_mean=('cate_pred','mean'),control_mean=('pred_spend_without_offer','mean'),treated_mean=('pred_spend_with_offer','mean'),candidates=('cate_pred','size'))
                g['relative_uplift_pct']=100*g['cate_mean']/g['control_mean'].replace(0,np.nan)
                bar(g,'cate_mean',group,f'{title}: средний дополнительный оборот / месяц, ₽',horizontal=True)
                table(g,f'Uplift по группам: {title}',f'uplift_{group}')
            st.caption('CATE — абсолютный дополнительный оборот в рублях за месяц. Относительный uplift вычисляется от прогноза без предложения; при нулевой базе не определён. Кандидаты разных ставок являются альтернативами, не суммируются в прибыль кампании.')
            h=u.groupby(['category_name','rate_pct'])['cate_pred'].mean().unstack()
            if not h.empty:
                plot(go.Figure(go.Heatmap(z=h.to_numpy(),x=h.columns.tolist(),y=h.index.tolist(),colorscale='RdYlGn',colorbar=dict(title='CATE, ₽'))).update_layout(title='Средний CATE: категория × ставка'))
            if not u.empty:
                plot(px.histogram(u,x='cate_pred',nbins=60,title='Распределение прогнозов CATE',color_discrete_sequence=PALETTE))
            table(u,'Детализация прогнозов','uplift_predictions',limit=1000)
        else: st.info('Прогнозов для выбранных фильтров нет или отсутствуют обязательные колонки.')
    else: st.info('Ожидается data/processed/uplift_final.parquet или uplift_v2.parquet.')
    st.markdown('### Исторические агрегаты аналитика')
    st.caption('Отдельные исторические агрегаты из data/uplift_results. Они не являются прогнозом финальной модели; фильтр сегмента применяется только при наличии соответствующей колонки.')
    for name,group,metric in [('uplift_by_category','category_name','uplift_pct'),('uplift_by_rate','rate_pct','uplift_pct'),('uplift_by_segment','segment','uplift_pct'),('economics_by_category','category_name','roi')]:
        d=read(DATA/'uplift_results'/f'{name}.csv')
        if 'category_id' in d: d=category_labels(d,categories)
        if 'segment' in d and strategy not in ['balanced','bank_score']:
            st.caption('Исторические банковские сегменты показаны отдельно от выбранных кластеров.')
            d=d[d['category_id'].isin(selected_categories)] if 'category_id' in d else d
        else: d=filtered(d)
        if present(d,group,metric):
            d[metric]=pd.to_numeric(d[metric],errors='coerce')
            bar(d,group,metric,name)
        if not d.empty: table(d,name,f'analyst_{name}')

elif page=='ML Models & Features':
    st.markdown('### Сравнение всех 11 вариантов моделей')
    st.caption('Временная валидация: обучение январь–июнь 2025, проверка июль–сентябрь 2025. MAE/RMSE измеряют ошибку прогноза расходов, а не напрямую качество причинного эффекта.')
    metric_sources=['model_metrics','model_comparison','extended_model_metrics','catboost_model_metrics','v3_model_metrics','ablation_metrics']
    metric_parts=[]
    for stem in metric_sources:
        d=read(PROCESSED/f'{stem}.parquet',PROCESSED/f'{stem}.csv',normalize_data=False)
        if present(d,'model','group','mae','rmse'):
            d=d.copy(); d['source']=stem
            metric_parts.append(d)
    if metric_parts:
        metrics=pd.concat(metric_parts,ignore_index=True)
        aliases={'S-Learner':'S-Learner V1','S-Learner-V1':'S-Learner V1','S-Learner-V2':'S-Learner V2','S-Learner-V3':'S-Learner V3','CatBoost-SLearner':'CatBoost S-Learner','CatBoost S-Learner':'CatBoost S-Learner','V3-A':'V3-A','V3-B':'V3-B','V3-C':'V3-C'}
        metrics['model']=metrics['model'].replace(aliases)
        metrics=metrics.drop_duplicates(['model','group'],keep='last')
        groups=metrics['group'].dropna().astype(str).unique().tolist()
        group=st.selectbox('Группа валидации',groups,index=groups.index('all') if 'all' in groups else 0)
        m=metrics[metrics['group'].astype(str)==group].copy()
        for metric in ['rmse','mae']:
            m[metric]=pd.to_numeric(m[metric],errors='coerce')
            bar(m,metric,'model',f'{metric.upper()} — меньше лучше',horizontal=True)
        table(m.sort_values('rmse'),'Метрики моделей','ml_metrics')
        with st.expander('Все группы и ставки валидации'): table(metrics,'Полные метрики','ml_metrics_all')
    else: st.info('Не найдены файлы метрик моделей в data/processed/.')
    st.markdown('### Важность признаков и ablation study')
    importance_sources=['feature_importance','feature_importance_v2','feature_importance_catboost','feature_importance_v3','feature_group_importance_v3','ablation_feature_importance']
    imp_name=st.selectbox('Набор важностей',importance_sources,index=1)
    imp=read(PROCESSED/f'{imp_name}.parquet',PROCESSED/f'{imp_name}.csv',normalize_data=False)
    if not imp.empty:
        if 'model' in imp:
            imodel=st.selectbox('Вариант модели',imp['model'].dropna().unique().tolist())
            imp=imp[imp['model']==imodel]
        fc=next((c for c in ['feature','feature_name','group'] if c in imp),None)
        ic=next((c for c in ['importance','gain','importance_gain','total_gain','total_importance','gain_sum'] if c in imp),None)
        if fc and ic:
            imp[ic]=pd.to_numeric(imp[ic],errors='coerce')
            bar(imp.nlargest(25,ic),ic,fc,'Топ признаков',horizontal=True)
        table(imp,'Важность признаков','feature_importance')
    else: st.info(f'Нет {imp_name}.parquet.')
    st.markdown('### Качество uplift и поддержка ставок')
    for stem in ['uplift_evaluation','uplift_ranking','treatment_support']:
        d=read(PROCESSED/f'{stem}.parquet',PROCESSED/f'{stem}.csv')
        if not d.empty:
            if 'rate_pct' in d: d=d[d['rate_pct'].isin(selected_rates)]
            if 'category_id' in d: d=d[d['category_id'].isin(selected_categories)]
            if stem=='uplift_evaluation' and present(d,'model','predicted_uplift','observed_uplift','rate_pct'):
                subset=d[d['group']=='all'] if 'group' in d else d
                plot(px.scatter(subset,x='observed_uplift',y='predicted_uplift',color='model',hover_data=['rate_pct'],title='Прогнозный и исторически оценённый uplift'))
            table(d,stem,stem)
        else: st.info(f'Нет {stem}.parquet.')

elif page=='Optimization & Economics':
    campaign_metrics()
    st.markdown('### Pareto: Score и прибыль')
    p=read(OUTPUT/'pareto'/'comparison_q4.csv',OUTPUT/'pareto'/'comparison_combined.csv',OUTPUT/'pareto'/'pareto_frontier.csv')
    frontier=read(OUTPUT/'pareto'/'pareto_frontier.csv')
    if present(p,'predicted_score','predicted_profit'):
        if 'period' in p: p=p[p['period'].astype(str).str.lower()=='q4']
        if not p.empty:
            fig=px.scatter(p,x='predicted_score',y='predicted_profit',color='candidate' if 'candidate' in p else None,hover_data=[c for c in ['cashback_weight','budget_utilization_pct','budget_cost'] if c in p],title='Q4: прогнозный Score vs прогнозная прибыль',color_discrete_sequence=PALETTE)
            fig.update_traces(marker=dict(size=10))
            if present(frontier,'predicted_score','predicted_profit'):
                f=frontier.sort_values('predicted_score')
                fig.add_trace(go.Scatter(x=f['predicted_score'],y=f['predicted_profit'],mode='lines+markers',name='Pareto frontier',line=dict(color='#59434B',dash='dash'),marker=dict(size=7)))
            fig.add_hline(y=0,line_dash='dot')
            plot(fig)
            table(p,'Эксперименты Pareto Q4','pareto_q4')
            table(frontier,'Эффективная граница Pareto','pareto_frontier')
    else: st.info('Ожидается output/pareto/comparison_q4.csv с predicted_score и predicted_profit.')
    st.markdown('### Экономика выбранных предложений')
    st.caption(f'Квартальный прирост = {months} × CATE. Номинальная стоимость = {months} × историческая база × ставка. Прогнозный кешбэк = {months} × прогноз расходов с предложением × ставка. Прибыль = дополнительный оборот × маржа − прогнозный кешбэк. Score = дополнительная маржа − {score_weight:g} × прогнозный кешбэк. Ставка делится на 100.')
    if not view.empty:
        matched=view.dropna(subset=['expected_profit','expected_score'])
        metric_row([('Номинальная стоимость (фильтр)',money(view['budget_cost'].sum(min_count=1))),('Доп. оборот (фильтр)',money(matched['incremental_turnover'].sum(min_count=1))),('Кешбэк (фильтр)',money(matched['expected_cashback'].sum(min_count=1))),('Прибыль (фильтр)',money(matched['expected_profit'].sum(min_count=1)))])
        if len(matched)<len(view): st.warning(f'Нет полных прогнозов для {len(view)-len(matched)} назначений; экономические суммы показаны только по сопоставленным строкам.')
        for group in [['category_name','rate_pct'],['segment']]:
            d=aggregate_economics(view,group)
            if not d.empty:
                label=group[0]
                bar(d,'expected_profit',label,'Прогнозная прибыль по '+('категориям' if label=='category_name' else 'сегментам'),color='rate_pct' if 'rate_pct' in d else None,horizontal=True)
                table(d,'Экономика: '+', '.join(group),'economics_'+label)
        table(view,'Экономика назначений','economics_detail')
    st.markdown('### Сверка с итоговым отчётом')
    if not econ.empty and report:
        pairs={'budget_cost':'actual_cost','incremental_turnover':'expected_incremental_turnover','expected_cashback':'expected_cashback','expected_profit':'expected_profit','expected_score':'expected_score'}
        check=[]
        for col,key in pairs.items():
            v=econ[col].sum(min_count=1) if econ[col].notna().all() else np.nan
            r=value(report.get(key))
            check.append({'metric':key,'report':r,'recalculated':v,'difference':v-r,'matches':bool(np.isclose(v,r,atol=.02,rtol=1e-8)) if np.isfinite(v) and np.isfinite(r) else None})
        table(pd.DataFrame(check),'Сверка полных данных','report_check')
        if all(x['matches'] is True for x in check): st.success('Пересчитанная экономика совпадает с report.json.')
        elif any(x['matches'] is False for x in check): st.warning('Есть расхождение между артефактами: проверьте, что submission, assignment, uplift и report относятся к одному запуску.')
    validation()

elif page=='Experiments & Backtest':
    st.markdown('### Оптимизация на разных ML-моделях')
    d=read(OUTPUT/'model_comparison'/'optimization_comparison.parquet',OUTPUT/'model_comparison'/'optimization_comparison.csv',OUTPUT/'optimization_comparison.csv')
    if present(d,'model','expected_score'): bar(d,'expected_score','model','Прогнозный Score разных моделей',horizontal=True)
    if present(d,'model','expected_profit'): bar(d,'expected_profit','model','Прогнозная прибыль разных моделей',horizontal=True)
    table(d,'Сравнение оптимизаций моделей','optimization_models')
    st.markdown('### Историческая проверка Q3 2025')
    st.caption('Это оценка по сопоставленным историческим наблюдениям, а не фактическая прибыль всей кампании. Разный охват ограничивает прямое сравнение.')
    bt=read(OUTPUT/'backtest_pooled'/'backtest_comparison.parquet',OUTPUT/'backtest_pooled'/'backtest_comparison.csv',OUTPUT/'backtest'/'backtest_comparison.csv')
    for col,title in [('historical_score_covered','Исторический Score поддержанной части'),('historical_profit_covered','Историческая прибыль поддержанной части'),('coverage_pct','Охват исторической оценки, %')]:
        if present(bt,'model',col): bar(bt,col,'model',title,horizontal=True)
    table(bt,'Исторический backtest','backtest')
    st.markdown('### Эксперименты с сегментацией')
    sc=read(PROCESSED/'segmentation_comparison.parquet',PROCESSED/'segmentation_comparison.csv')
    table(sc,'Кластеризация, качество и размеры групп','clustering')
    stab=read(PROCESSED/'segmentation_stability.parquet',PROCESSED/'segmentation_stability.csv')
    table(stab,'Стабильность сегментации (ARI)','stability')
    for period in ['q3','q4']:
        d=read(OUTPUT/'segmentation_comparison'/f'comparison_{period}.csv')
        if not d.empty:
            cols=[c for c in ['model','method','n_clusters'] if c in d]
            if cols:
                d['configuration']=d[cols].astype(str).agg(' / '.join,axis=1)
                col='historical_score_covered' if period=='q3' else 'predicted_score'
                bar(d,col,'configuration',f'{period.upper()}: Score разных сегментаций',horizontal=True)
            table(d,f'Экономическое сравнение сегментаций {period.upper()}',f'segmentation_{period}')
    st.markdown('### Все эксперименты Pareto')
    table(read(OUTPUT/'pareto'/'all_experiments.csv'),'Все веса и конфигурации Pareto','pareto_all')
    table(read(OUTPUT/'pareto'/'comparison_combined.csv'),'Прогноз Q4 и историческая проверка Q3','pareto_combined')

else:
    st.markdown('### Источники данных и выгрузки')
    rows=[]
    for base_dir in [RAW,PROCESSED,OUTPUT,DATA/'uplift_results']:
        if base_dir.exists():
            for p in sorted(base_dir.rglob('*')):
                if p.is_file() and p.suffix.lower() in ['.csv','.parquet','.pq','.json','.png']:
                    rows.append({'path':rel(p),'size_mb':round(p.stat().st_size/1024**2,3)})
    inventory=pd.DataFrame(rows)
    table(inventory,'Локальные артефакты','inventory')
    if rows:
        paths=[row['path'] for row in rows if Path(row['path']).suffix in ['.csv','.parquet','.pq','.json'] and Path(row['path']).name!='transactions.csv']
        if paths:
            choice=st.selectbox('Файл для просмотра',paths)
            p=ROOT/choice
            if st.button('Открыть выбранный файл'):
                if p.stat().st_size>100*1024**2:
                    st.warning('Файл больше 100 МБ; для экономии памяти не открывается полностью в интерфейсе.')
                elif p.suffix=='.json': st.json(json_file(p))
                else: table(read(p,normalize_data=False),p.name,limit=1000)
    st.markdown('### Отчёт выбранной стратегии')
    if report: st.json(report,expanded=False)
    st.markdown('### Архивы итоговых стратегий')
    for key in STRATEGIES:
        p=OUTPUT/'strategies'/key/'submission.csv'
        if p.is_file(): st.download_button(f'Скачать {key}: submission.csv',p.read_bytes(),f'{key}_submission.csv','text/csv',key=f'archive_{key}')
    st.caption('Клиентские артефакты предназначены для закрытого командного использования, не для публичной загрузки.')

st.divider()
st.caption('BI — аналитическая витрина. Прогнозные показатели не являются фактической прибылью. Официальная проверка сдачи: scripts/check_submission.py.')

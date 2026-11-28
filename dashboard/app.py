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
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
OUTPUT = ROOT / "output"
ALLOWED_RATES = {1, 2, 3, 5, 7, 10}
DEFAULT_SCORE_PENALTY = 0.7

st.set_page_config(page_title="Cashback Optimizer | BI", page_icon="💳", layout="wide")

# ===========================================================================
# ТЕМА: белый фон, нежно-розовый и сливочно-жёлтый акценты
# ===========================================================================
PASTEL_PINK = "#E9A6BF"
PASTEL_PINK_SOFT = "#F4F4F5"
PASTEL_PINK_DEEP = "#E9A6BF"
BUTTER_YELLOW = "#F3D98B"
BUTTER_YELLOW_SOFT = "#F3F4F5"
PASTEL_MINT = "#C9CDD2"
PASTEL_PEACH = "#F8DCCB"
PASTEL_SKY = "#DCEAF5"
PASTEL_CREAM = "#FFFFFF"
PASTEL_TEXT = "#59434B"
POSITIVE = "#9BCBB0"
NEGATIVE = "#E6A0A8"
PASTEL_SEQUENCE = ["#C9CDD2", "#F3D98B", "#E9A6BF"]
PASTEL_DIVERGING = [[0.0, "#E9A6BF"], [0.25, "#F4F4F5"], [0.5, "#FFFFFF"], [0.75, "#F3D98B"], [1.0, "#C9CDD2"]]
PASTEL_CONTINUOUS = [[0.0, "#C9CDD2"], [0.5, "#F3D98B"], [1.0, "#E9A6BF"]]

st.markdown(
    f"""
    <style>
    .stApp {{ background: #FFFFFF; color: {PASTEL_TEXT}; }}
    [data-testid="stHeader"] {{ background: #FFFFFF; }}
    h1, h2, h3, h4 {{ color: {PASTEL_TEXT} !important; letter-spacing: .15px; }}
    h1 {{ border-bottom: 2px solid {PASTEL_PINK}; padding-bottom: 7px; }}
    section[data-testid="stSidebar"] {{ background: #F3F4F5; border-right: 1px solid #C9CDD2; }}
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ color: {PASTEL_TEXT} !important; }}
    div[data-testid="stMetric"] {{ background: {PASTEL_PINK_SOFT}; border: 1px solid {PASTEL_PINK}; border-radius: 14px; padding: 12px 16px; }}
    div[data-testid="stMetricLabel"] {{ color: {PASTEL_TEXT} !important; }}
    div[data-testid="stMetricValue"] {{ color: {PASTEL_TEXT} !important; font-size: clamp(1.25rem, 2.2vw, 2rem) !important; line-height: 1.2 !important; overflow-wrap: anywhere !important; white-space: normal !important; }}
    div[data-testid="stMetric"] {{ min-width: 0 !important; }}
    .stButton > button, .stDownloadButton > button {{ background: {PASTEL_PINK}; color: {PASTEL_TEXT}; border: 1px solid {PASTEL_PINK_DEEP}; border-radius: 10px; }}
    .stButton > button:hover, .stDownloadButton > button:hover {{ background: {BUTTER_YELLOW}; color: {PASTEL_TEXT}; border-color: #E8D58A; }}
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {{ background: #FFFFFF !important; border: 1px solid {PASTEL_PINK} !important; border-radius: 9px !important; }}
    div[data-baseweb="tag"] {{ background: {PASTEL_PINK} !important; color: {PASTEL_TEXT} !important; border-radius: 7px !important; padding: 1px 5px !important; margin: 2px !important; font-size: 0.78rem !important; }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] {{ min-height: 36px !important; }}
    section[data-testid="stSidebar"] .stMultiSelect {{ margin-bottom: 0.35rem !important; }}
    section[data-testid="stSidebar"] details {{ margin: 0.25rem 0 !important; }}
    details {{ background: #F3F4F5; border: 1px solid #C9CDD2; border-radius: 12px; padding: 6px 10px; }}
    hr {{ border-top: 1px solid {PASTEL_PINK}; }}
    div[data-testid="stAlert"] {{ background: #F3F4F5; border-color: #C9CDD2; color: {PASTEL_TEXT}; }}
    div[data-testid="stNotification"] {{ background: #F3F4F5; border-color: #C9CDD2; }}
    div[data-testid="stDataFrame"] {{ border: 1px solid {PASTEL_PINK}; border-radius: 12px; overflow: hidden; }}
    </style>
    """, unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Форматирование
# ---------------------------------------------------------------------------
def money(value):
    try:
        if pd.isna(value):
            return "—"
        return f"{float(value):,.2f} ₽".replace(",", " ")
    except (TypeError, ValueError):
        return "—"


def number(value):
    try:
        return f"{float(value):,.0f}".replace(",", " ")
    except (TypeError, ValueError):
        return "—"


def compact_money(value):
    """Compact overview metric while retaining the exact value in supporting text."""
    try:
        if pd.isna(value):
            return "Нет данных"
        value = float(value)
        if abs(value) >= 1_000_000:
            return f"{value / 1_000_000:,.2f} млн ₽".replace(",", " ")
        if abs(value) >= 1_000:
            return f"{value / 1_000:,.1f} тыс. ₽".replace(",", " ")
        return money(value)
    except (TypeError, ValueError):
        return "Нет данных"


# ---------------------------------------------------------------------------
# Plotly-хелпер: применить пастельную тему к любой фигуре
# ---------------------------------------------------------------------------
def pastel_layout(fig):
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=PASTEL_TEXT, family="Inter, system-ui, sans-serif"),
        title_font=dict(color=PASTEL_TEXT, size=16),
        legend=dict(
            bgcolor="rgba(251,227,236,0.65)",
            bordercolor=PASTEL_PINK,
            borderwidth=1,
        ),
        colorway=PASTEL_SEQUENCE,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    fig.update_xaxes(gridcolor="#F3E9EC", linecolor=PASTEL_PINK, zerolinecolor=PASTEL_PINK)
    fig.update_yaxes(gridcolor="#F3E9EC", linecolor=PASTEL_PINK, zerolinecolor=PASTEL_PINK)
    return fig


def pastel(fig):
    return pastel_layout(fig)


# Цвета показателей по знаку и сегментов по типу
NEUTRAL = "#C9CDD2"
SEGMENT_COLORS = {
    "mass": NEUTRAL,
    "affluent": "#F3D98B",
    "premium": "#E9A6BF",
}


def get_sign_color(value):
    if pd.isna(value) or value == 0:
        return NEUTRAL
    return POSITIVE if value > 0 else NEGATIVE


# ---------------------------------------------------------------------------
# Чтение файлов
# ---------------------------------------------------------------------------
def read_csv_file(path: Path) -> pd.DataFrame:
    """Читает CSV с запятой или точкой с запятой, включая UTF-8 BOM."""
    try:
        return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    except Exception:
        try:
            return pd.read_csv(path, sep=";", encoding="utf-8-sig")
        except Exception:
            return pd.read_csv(path, encoding="utf-8-sig")


def find_file(names, folders):
    for folder in folders:
        for name in names:
            candidate = folder / name
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


def read_table(stems, folders):
    """Читает первый найденный parquet/pq/csv из папок в порядке приоритета."""
    for folder in folders:
        for stem in stems:
            for suffix in (".parquet", ".pq"):
                path = folder / f"{stem}{suffix}"
                if path.exists():
                    try:
                        return pd.read_parquet(path), path
                    except Exception as exc:
                        st.warning(f"Не удалось прочитать {path.relative_to(ROOT)}: {exc}")
            path = folder / f"{stem}.csv"
            if path.exists():
                try:
                    return read_csv_file(path), path
                except Exception as exc:
                    st.warning(f"Не удалось прочитать {path.relative_to(ROOT)}: {exc}")
    return pd.DataFrame(), None


def read_json_file(path):
    if path is None:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        st.warning(f"Не удалось прочитать {path.name}: {exc}")
        return {}


# ---------------------------------------------------------------------------
# Нормализация колонок
# ---------------------------------------------------------------------------
def normalize_columns(df):
    if df.empty:
        return df
    out = df.copy()
    out.columns = [str(c).strip().replace("\ufeff", "") for c in out.columns]
    aliases = {
        "segment_id": ["segment_id", "segment"],
        "category_name": ["category_name", "name"],
        "monthly_base": ["monthly_base", "monthly_base_2024", "avg_monthly_spend",
                         "baseline_monthly", "monthly_amount", "monthly_base_2024_rub"],
        "budget_cost": ["budget_cost", "budget_used", "cashback_cost"],
        "expected_profit": ["expected_profit", "quarterly_expected_profit", "profit"],
        "cate_pred": ["cate_pred", "cate", "uplift_pred"],
        "month": ["month", "campaign_month", "period"],
    }
    rename = {}
    for target, candidates in aliases.items():
        if target not in out.columns:
            for candidate in candidates:
                if candidate in out.columns:
                    rename[candidate] = target
                    break
    if rename:
        out = out.rename(columns=rename)
    return out


def numeric_columns(df, columns):
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


# ---------------------------------------------------------------------------
# Загрузка данных
# ---------------------------------------------------------------------------
def load_data():
    users, users_path = read_table(["users"], [DATA, DATA / "raw", PROCESSED, OUTPUT])
    categories, categories_path = read_table(["categories"], [DATA, DATA / "raw", PROCESSED, OUTPUT])
    offers_log, offers_path = read_table(["offers_log"], [DATA, DATA / "raw", PROCESSED, OUTPUT])
    monthly_base, monthly_base_path = read_table(
        ["monthly_base", "baseline_user_category_2024", "baseline"],
        [PROCESSED, DATA, OUTPUT],
    )
    budget_data, budget_path = read_table(["budget"], [PROCESSED, DATA, OUTPUT])
    uplift, uplift_path = read_table(["uplift", "uplift_predictions"], [PROCESSED, OUTPUT, DATA])
    comparison, comparison_path = read_table(
        ["optimization_comparison"],
        [OUTPUT, PROCESSED, DATA],
    )
    pareto, pareto_path = read_table(["pareto", "pareto_frontier"], [OUTPUT, PROCESSED, DATA])
    segment_offers, segment_offers_path = read_table(["segment_offers"], [OUTPUT, PROCESSED, DATA])
    submission, submission_path = read_table(["submission"], [OUTPUT, PROCESSED, DATA])
    model_metrics, model_metrics_path = read_table(
        ["model_metrics", "baseline_vs_slearner", "uplift_metrics"],
        [OUTPUT, PROCESSED, DATA],
    )
    rules_path = find_file(["offer_rules.json"], [DATA, DATA / "raw", PROCESSED, OUTPUT])
    rules = read_json_file(rules_path)

    frames = {
        "users": users, "categories": categories, "offers_log": offers_log,
        "monthly_base": monthly_base, "budget": budget_data, "uplift": uplift,
        "comparison": comparison, "pareto": pareto, "segment_offers": segment_offers,
        "submission": submission, "model_metrics": model_metrics,
    }
    paths = {
        "users": users_path, "categories": categories_path, "offers_log": offers_path,
        "monthly_base": monthly_base_path, "budget": budget_path, "uplift": uplift_path,
        "comparison": comparison_path, "pareto": pareto_path,
        "segment_offers": segment_offers_path, "submission": submission_path,
        "model_metrics": model_metrics_path,
        "offer_rules": rules_path,
    }
    frames = {key: normalize_columns(value) for key, value in frames.items()}
    return frames, paths, rules


def load_uplift_results():
    """Загружает агрегаты этапа 3 из data/uplift_results/ (если они переданы)."""
    folder = DATA / "uplift_results"
    names = {
        "category": "uplift_by_category.csv",
        "rate": "uplift_by_rate.csv",
        "segment": "uplift_by_segment.csv",
        "economics": "economics_by_category.csv",
    }
    tables = {}
    for key, filename in names.items():
        path = folder / filename
        if path.exists():
            try:
                tables[key] = read_csv_file(path)
            except Exception as exc:
                st.warning(f"Не удалось прочитать {path.relative_to(ROOT)}: {exc}")
                tables[key] = pd.DataFrame()
        else:
            tables[key] = pd.DataFrame()
    return tables


def normalize_submission(df):
    if df.empty:
        return df
    out = df.copy()
    aliases = {
        "user_id": ["user_id", "client_id"],
        "category_id": ["category_id", "cat_id"],
        "rate_pct": ["rate_pct", "cashback_rate", "rate"],
    }
    rename = {}
    for target, candidates in aliases.items():
        if target not in out.columns:
            for candidate in candidates:
                if candidate in out.columns:
                    rename[candidate] = target
                    break
    out = out.rename(columns=rename)
    required = ["user_id", "category_id", "rate_pct"]
    return out[required].copy() if all(col in out.columns for col in required) else pd.DataFrame()


frames, source_paths, offer_rules = load_data()
users = frames["users"]
categories = frames["categories"]
offers_log = frames["offers_log"]
monthly_base = frames["monthly_base"]
budget_data = frames["budget"]
uplift = frames["uplift"]
comparison = frames["comparison"]
pareto = frames["pareto"]
segment_offers = frames["segment_offers"]
submission = normalize_submission(frames["submission"])
model_metrics = frames["model_metrics"]
stage3 = load_uplift_results()

# offers_log хранит месяц как month_index: 1 = 2024-01, 13 = 2025-01.
# Переводим индекс в YYYY-MM до построения фильтра месяца.
if not offers_log.empty and "month" not in offers_log.columns and "month_index" in offers_log.columns:
    _month_index = pd.to_numeric(offers_log["month_index"], errors="coerce")
    offers_log["month"] = _month_index.map(
        lambda value: str(pd.Period("2024-01", freq="M") + int(value) - 1)
        if pd.notna(value) else np.nan
    )


# ---------------------------------------------------------------------------
# Сайдбар: навигация, фильтры, загрузка
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("💳 Cashback BI")
    st.caption("Персональный кешбэк · аналитическая панель")
    page = st.radio(
        "Раздел",
        ["Overview", "Segments & Offers", "Uplift Analytics", "Optimization & Economics"],
        label_visibility="collapsed",
    )
    st.divider()
    with st.expander("Фильтры", expanded=False):
        segment_values = []
        if "segment_id" in users.columns:
            segment_values = sorted(users["segment_id"].dropna().astype(str).unique().tolist())
        selected_segments = st.multiselect("Сегмент", segment_values, default=segment_values)

        category_options = []
        if "category_id" in categories.columns:
            category_options = sorted(
                pd.to_numeric(categories["category_id"], errors="coerce").dropna().astype(int).unique().tolist()
            )
        selected_categories = st.multiselect("Категория", category_options, default=category_options)

        rate_options = sorted(ALLOWED_RATES)
        selected_rates = st.multiselect("Ставка кешбэка, %", rate_options, default=rate_options)


    observed_months = set()
    for _df in (offers_log, uplift, submission):
        if not _df.empty and "month" in _df.columns:
            observed_months.update(_df["month"].dropna().astype(str).str.slice(0, 7))
    evaluation_period = offer_rules.get("months", {}).get("evaluation", [])
    if len(evaluation_period) >= 2:
        try:
            observed_months.update(pd.period_range(evaluation_period[0], evaluation_period[-1], freq="M").astype(str))
        except Exception:
            pass
    month_options = sorted(observed_months)
    with st.expander("Период кампании", expanded=False):
        selected_months = st.multiselect(
            "Месяцы", month_options, default=month_options,
            help="Применяется к таблицам с колонкой month. Квартальный агрегат uplift нельзя достоверно разделить по месяцам."
        )

    st.divider()
    st.markdown("**Загрузить артефакты команды**")
    uploaded = st.file_uploader(
        "CSV / Parquet (можно выбрать несколько)",
        type=["csv", "parquet", "pq"],
        accept_multiple_files=True,
        help="Файлы из data/processed/ и output/ загружаются автоматически. Загрузка здесь — временная замена до появления файлов в репозитории.",
    )
    if uploaded:
        for file in uploaded:
            try:
                if file.name.endswith((".parquet", ".pq")):
                    df = pd.read_parquet(io.BytesIO(file.getvalue()))
                else:
                    df = pd.read_csv(io.BytesIO(file.getvalue()), sep=None, engine="python")
                st.session_state[f"upload_{Path(file.name).stem}"] = normalize_columns(df)
            except Exception as exc:
                st.error(f"{file.name}: {exc}")


def apply_upload(stem, current):
    uploaded_df = st.session_state.get(f"upload_{stem}")
    if isinstance(uploaded_df, pd.DataFrame):
        source_paths[stem] = Path(f"<uploaded>/{stem}")
        return uploaded_df
    return current


users = apply_upload("users", users)
categories = apply_upload("categories", categories)
offers_log = apply_upload("offers_log", offers_log)
monthly_base = apply_upload("monthly_base", monthly_base)
budget_data = apply_upload("budget", budget_data)
uplift = apply_upload("uplift", uplift)
comparison = apply_upload("optimization_comparison", comparison)
pareto = apply_upload("pareto", pareto)
segment_offers = apply_upload("segment_offers", segment_offers)
submission = normalize_submission(apply_upload("submission", submission))
model_metrics = apply_upload("model_metrics", model_metrics)


# ---------------------------------------------------------------------------
# Приведение типов
# ---------------------------------------------------------------------------
users = numeric_columns(users, ["user_id"])
categories = numeric_columns(categories, ["category_id", "m_c", "r_max_pct", "eligible"])
offers_log = numeric_columns(offers_log, ["user_id", "category_id", "rate_pct"])
monthly_base = numeric_columns(monthly_base, ["user_id", "category_id", "monthly_base"])
budget_data = numeric_columns(budget_data, ["monthly_turnover", "quarterly_turnover", "budget_share", "quarterly_budget"])
uplift = numeric_columns(uplift, ["user_id", "category_id", "rate_pct", "cate_pred", "pred_spend_without_offer", "m_c"])
submission = numeric_columns(submission, ["user_id", "category_id", "rate_pct"])
pareto = numeric_columns(pareto, ["coverage", "expected_profit", "budget_cost", "budget_used", "is_selected"])
comparison = numeric_columns(comparison, ["expected_profit", "budget_cost", "budget_used", "coverage"])
segment_offers = numeric_columns(segment_offers, ["category_id", "rate_pct", "expected_profit", "budget_cost"])

user_segments = (
    users[["user_id", "segment_id"]].drop_duplicates("user_id")
    if {"user_id", "segment_id"}.issubset(users.columns)
    else pd.DataFrame(columns=["user_id", "segment_id"])
)
category_dim = (
    categories[[c for c in ["category_id", "category_name", "m_c", "eligible", "r_max_pct"] if c in categories.columns]]
    .drop_duplicates("category_id")
    if "category_id" in categories.columns
    else pd.DataFrame()
)

# Нормализуем историю назначений
if not offers_log.empty:
    if not category_dim.empty and "category_name" not in offers_log.columns:
        offers_log = offers_log.merge(category_dim[["category_id", "category_name"]], on="category_id", how="left")

    if "month" in offers_log.columns:
        offers_log["month"] = offers_log["month"].astype(str).str.slice(0, 7)
    else:
        for date_col in ("ts", "date", "offer_date", "created_at", "start_date"):
            if date_col in offers_log.columns:
                parsed = pd.to_datetime(offers_log[date_col], errors="coerce")
                if parsed.notna().any():
                    offers_log["month"] = parsed.dt.strftime("%Y-%m")
                    break

    if "rate_pct" not in offers_log.columns:
        for candidate in ("rate", "cashback_rate"):
            if candidate in offers_log.columns:
                offers_log = offers_log.rename(columns={candidate: "rate_pct"})
                break

# Обогащаем таблицы
if not monthly_base.empty and {"user_id", "category_id", "monthly_base"}.issubset(monthly_base.columns):
    monthly_base = monthly_base[["user_id", "category_id", "monthly_base"]].drop_duplicates(["user_id", "category_id"])
    monthly_base["monthly_base"] = pd.to_numeric(monthly_base["monthly_base"], errors="coerce").fillna(0).clip(lower=0)
    if not category_dim.empty:
        monthly_base = monthly_base.merge(category_dim, on="category_id", how="left")
    if not user_segments.empty:
        monthly_base = monthly_base.merge(user_segments, on="user_id", how="left")

if not uplift.empty:
    if "m_c" not in uplift.columns and not categories.empty and {"category_id", "m_c"}.issubset(categories.columns):
        uplift = uplift.merge(categories[["category_id", "m_c"]].drop_duplicates("category_id"), on="category_id", how="left")
    if not category_dim.empty and "category_name" not in uplift.columns:
        uplift = uplift.merge(category_dim[["category_id", "category_name"]], on="category_id", how="left")
    if not user_segments.empty and "segment_id" not in uplift.columns:
        uplift = uplift.merge(user_segments, on="user_id", how="left")
    if not monthly_base.empty and "monthly_base" not in uplift.columns:
        uplift = uplift.merge(
            monthly_base[["user_id", "category_id", "monthly_base"]],
            on=["user_id", "category_id"], how="left",
        )
    # cate_pred из src/uplift.py — абсолютный прирост оборота в рублях за месяц.
    # Переводим его в относительный uplift, чтобы использовать заданную формулу:
    # expected_extra_volume = uplift_rate * base_volume.
    if {"cate_pred", "monthly_base", "rate_pct", "m_c"}.issubset(uplift.columns):
        base = pd.to_numeric(uplift["monthly_base"], errors="coerce").fillna(0).clip(lower=0)
        delta = pd.to_numeric(uplift["cate_pred"], errors="coerce").fillna(0)
        uplift["uplift_rate"] = np.where(base > 0, delta / base, np.nan)
        uplift["base_volume"] = base
        uplift["expected_extra_volume"] = np.where(base > 0, uplift["uplift_rate"] * base, delta)
        mc = pd.to_numeric(uplift["m_c"], errors="coerce")
        mc = np.where(mc > 1, mc / 100, mc)
        uplift["cashback_cost"] = base * pd.to_numeric(uplift["rate_pct"], errors="coerce").fillna(0) / 100 * 3
        uplift["bank_margin"] = (base + uplift["expected_extra_volume"]) * mc - uplift["cashback_cost"]
        uplift["budget_cost"] = uplift["cashback_cost"]


# ---------------------------------------------------------------------------
# Фильтрация
# ---------------------------------------------------------------------------
def filter_frame(df):
    if df.empty:
        return df
    out = df.copy()
    if segment_values and "segment_id" in out.columns:
        out = out[out["segment_id"].astype(str).isin(selected_segments)]
    if category_options and "category_id" in out.columns:
        out = out[pd.to_numeric(out["category_id"], errors="coerce").isin(selected_categories)]
    if rate_options and "rate_pct" in out.columns:
        out = out[pd.to_numeric(out["rate_pct"], errors="coerce").isin(selected_rates)]
    if month_options and "month" in out.columns:
        out = out[out["month"].astype(str).str.slice(0, 7).isin(selected_months)]
    return out


filtered_monthly_base = filter_frame(monthly_base)
filtered_uplift = filter_frame(uplift)
filtered_offers_log = offers_log.copy()
if not filtered_offers_log.empty:
    if not user_segments.empty and "segment_id" not in filtered_offers_log.columns:
        filtered_offers_log = filtered_offers_log.merge(user_segments, on="user_id", how="left")
    filtered_offers_log = filter_frame(filtered_offers_log)

offer_view_all = submission.copy()
if not offer_view_all.empty:
    if not user_segments.empty:
        offer_view_all = offer_view_all.merge(user_segments, on="user_id", how="left")
    if not category_dim.empty:
        offer_view_all = offer_view_all.merge(category_dim, on="category_id", how="left")
    if not monthly_base.empty:
        offer_view_all = offer_view_all.merge(
            monthly_base[["user_id", "category_id", "monthly_base"]].drop_duplicates(["user_id", "category_id"]),
            on=["user_id", "category_id"], how="left",
        )
        offer_view_all["monthly_base"] = pd.to_numeric(offer_view_all["monthly_base"], errors="coerce").fillna(0).clip(lower=0)
        offer_view_all["budget_cost"] = offer_view_all["monthly_base"] * offer_view_all["rate_pct"] / 100 * 3
    else:
        offer_view_all["budget_cost"] = np.nan
offer_view = filter_frame(offer_view_all)


# ---------------------------------------------------------------------------
# Бюджет и общие параметры
# ---------------------------------------------------------------------------
budget_summary = budget_data.iloc[0].to_dict() if not budget_data.empty else {}
quarterly_budget = pd.to_numeric(pd.Series([budget_summary.get("quarterly_budget", np.nan)]), errors="coerce").iloc[0]
if pd.isna(quarterly_budget) and not monthly_base.empty:
    total_monthly_base = monthly_base["monthly_base"].sum()
    quarterly_budget = total_monthly_base * 3 * float(offer_rules.get("budget_share_of_organic_spend", 0.0025))
budget_share = float(offer_rules.get("budget_share_of_organic_spend", budget_summary.get("budget_share", 0.0025)))
score_penalty = float(offer_rules.get("score_cashback_penalty", DEFAULT_SCORE_PENALTY))

n_users = users["user_id"].nunique() if "user_id" in users.columns else 0
n_categories = categories["category_id"].nunique() if "category_id" in categories.columns else 0
monthly_turnover = pd.to_numeric(pd.Series([budget_summary.get("monthly_turnover", np.nan)]), errors="coerce").iloc[0]
quarterly_turnover = pd.to_numeric(pd.Series([budget_summary.get("quarterly_turnover", np.nan)]), errors="coerce").iloc[0]
if pd.isna(monthly_turnover) and not monthly_base.empty:
    monthly_turnover = monthly_base["monthly_base"].sum()
if pd.isna(quarterly_turnover) and pd.notna(monthly_turnover):
    quarterly_turnover = monthly_turnover * 3


st.title("Cashback Offer Optimizer")
st.caption("BI-панель для анализа базового оборота, истории назначений, uplift, оптимизации и экономики.")


# ===========================================================================
# 1. OVERVIEW
# ===========================================================================
if page == "Overview":
    st.subheader("Обзор проекта")

    if not monthly_base.empty and "monthly_base" in monthly_base.columns:
        total_monthly_base = filtered_monthly_base["monthly_base"].sum()
        base_clients = filtered_monthly_base["user_id"].nunique() if "user_id" in filtered_monthly_base.columns else 0
        base_pairs = (
            filtered_monthly_base[["user_id", "category_id"]].drop_duplicates().shape[0]
            if {"user_id", "category_id"}.issubset(filtered_monthly_base.columns)
            else len(filtered_monthly_base)
        )
    else:
        total_monthly_base, base_clients, base_pairs = np.nan, 0, 0

    expected_profit_val = np.nan
    coverage_val = np.nan
    if not comparison.empty and "expected_profit" in comparison.columns:
        best = comparison.sort_values("expected_profit", ascending=False).iloc[0]
        expected_profit_val = pd.to_numeric(pd.Series([best.get("expected_profit")]), errors="coerce").iloc[0]
        if "coverage" in comparison.columns:
            coverage_val = pd.to_numeric(pd.Series([best.get("coverage")]), errors="coerce").iloc[0]

    metrics = st.columns(4)
    metrics[0].metric("Базовый месячный оборот", compact_money(total_monthly_base), help=f"Точное значение: {money(total_monthly_base)}")
    metrics[1].metric("Клиенты в базе", number(base_clients))
    metrics[2].metric("Ожидаемая прибыль / квартал", money(expected_profit_val) if pd.notna(expected_profit_val) else "Нет данных")
    metrics[3].metric("Охват назначениями", f"{coverage_val:.1%}" if pd.notna(coverage_val) else "Нет данных")
    if comparison.empty or not {"expected_profit", "coverage"}.issubset(comparison.columns):
        st.caption("Ожидаемая прибыль и охват не рассчитаны: в проекте отсутствует optimization_comparison.csv с expected_profit и coverage.")
    st.caption(
        f"База: {money(monthly_turnover)} в месяц · квартальный оборот: {money(quarterly_turnover)} · "
        f"доля бюджета: {budget_share:.2%}"
    )
    st.divider()

    st.markdown("#### Распределение бюджета по категориям")
    if not monthly_base.empty and "category_id" in monthly_base.columns:
        cat_key = "category_name" if "category_name" in monthly_base.columns else "category_id"
        if not filtered_uplift.empty and "budget_cost" in filtered_uplift.columns:
            budget_by_cat = filtered_uplift.groupby(cat_key, as_index=False)["budget_cost"].sum()
        else:
            budget_by_cat = (
                filtered_monthly_base.groupby(cat_key, as_index=False)["monthly_base"].sum()
                .rename(columns={"monthly_base": "budget_cost"})
            )
        budget_by_cat = budget_by_cat.sort_values("budget_cost", ascending=False)
        fig = px.bar(
            budget_by_cat, x="budget_cost", y=cat_key, orientation="h",
            labels={"budget_cost": "Бюджет, ₽", cat_key: "Категория"},
            title="Квартальный бюджет по категориям",
            color="budget_cost",
            color_continuous_scale=[PASTEL_PINK_SOFT, PASTEL_PINK, PASTEL_PINK_DEEP],
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(pastel(fig), width="stretch")
    else:
        st.info("Ожидается monthly_base.parquet или uplift.parquet для расчёта распределения бюджета.")

    with st.expander("Источники данных (технический блок)"):
        status_rows = []
        for key, label in [
            ("users", "users.csv"), ("categories", "categories.csv"), ("offers_log", "offers_log.csv"),
            ("monthly_base", "monthly_base.parquet"), ("budget", "budget.parquet"),
            ("uplift", "uplift.parquet"), ("comparison", "optimization_comparison.csv"),
            ("pareto", "pareto.csv"), ("segment_offers", "segment_offers.parquet"),
            ("submission", "submission.csv"), ("model_metrics", "model_metrics.csv"),
            ("offer_rules", "offer_rules.json"),
        ]:
            path = source_paths.get(key)
            loaded = (not frames.get(key, pd.DataFrame()).empty) if key != "offer_rules" else bool(offer_rules)
            if path and path.exists():
                path_str = str(path.relative_to(ROOT))
            elif path:
                path_str = str(path)
            else:
                path_str = "—"
            status_rows.append([label, "Да" if loaded else "Нет", path_str])
        st.dataframe(pd.DataFrame(status_rows, columns=["Файл", "Загружен", "Путь"]),
                     width="stretch", hide_index=True)


# ===========================================================================
# 2. SEGMENTS & OFFERS
# ===========================================================================
elif page == "Segments & Offers":
    st.subheader("Сегменты и предложения")

    st.markdown("### Профили сегментов")
    if not user_segments.empty:
        seg_filtered = user_segments.copy()
        if segment_values:
            seg_filtered = seg_filtered[seg_filtered["segment_id"].astype(str).isin(selected_segments)]

        if not seg_filtered.empty:
            seg = seg_filtered.groupby("segment_id", as_index=False).agg(clients=("user_id", "nunique"))
            seg["share_pct"] = seg["clients"] / max(seg["clients"].sum(), 1) * 100

            fig = px.bar(
                seg.sort_values("clients", ascending=True), x="clients", y="segment_id",
                orientation="h", text="clients", title="Размер сегментов (клиенты)",
                color="segment_id", color_discrete_sequence=PASTEL_SEQUENCE,
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(pastel(fig), width="stretch")

            profile = seg.copy()
            if not filtered_monthly_base.empty and "segment_id" in filtered_monthly_base.columns:
                seg_base = filtered_monthly_base.groupby("segment_id", as_index=False).agg(
                    monthly_base=("monthly_base", "sum"))
                profile = profile.merge(seg_base, on="segment_id", how="left")
            if not filtered_offers_log.empty and "segment_id" in filtered_offers_log.columns:
                seg_off = filtered_offers_log.groupby("segment_id", as_index=False).agg(
                    offers=("category_id", "count"), clients_off=("user_id", "nunique"))
                profile = profile.merge(seg_off, on="segment_id", how="left")
                profile["offers_per_client"] = profile["offers"] / profile["clients_off"].clip(lower=1)

            display_cols = [c for c in ["segment_id", "clients", "share_pct", "monthly_base", "offers_per_client"]
                            if c in profile.columns]
            st.dataframe(profile[display_cols], width="stretch", hide_index=True)
        else:
            st.info("По выбранным сегментам нет данных.")
    else:
        st.info("В users.csv не найдена колонка segment/segment_id.")

    st.markdown("### Категории и ставки кешбэка")
    if not segment_offers.empty:
        st.dataframe(filter_frame(segment_offers), width="stretch", hide_index=True)
    else:
        st.info("Ожидается segment_offers.parquet с назначенными ставками по сегментам.")

    st.markdown("### Итоговые предложения и проверка назначений")
    if not offer_view.empty:
        st.success(f"Загружено {number(len(offer_view))} назначений для {number(offer_view['user_id'].nunique())} клиентов.")

        issues = []
        if offer_view.duplicated(["user_id", "category_id"]).any():
            issues.append(f"Дубли по паре user_id/category_id: {int(offer_view.duplicated(['user_id', 'category_id']).sum())}.")
        max_cats = int(offer_rules.get("max_categories_per_client_month", offer_rules.get("max_categories_per_client", 3)))
        per_user = offer_view.groupby("user_id")["category_id"].nunique()
        if (per_user > max_cats).any():
            issues.append(f"Клиентов с более чем {max_cats} категориями: {int((per_user > max_cats).sum())}.")
        allowed_rates = set(offer_rules.get("rate_grid_pct", sorted(ALLOWED_RATES)))
        if "rate_pct" in offer_view.columns:
            invalid = ~offer_view["rate_pct"].isin(allowed_rates)
            if invalid.any():
                issues.append(f"Строк с недопустимой ставкой: {int(invalid.sum())}.")
        if not users.empty and "user_id" in users.columns:
            unknown_users = ~offer_view["user_id"].isin(users["user_id"])
            if unknown_users.any():
                issues.append(f"Строк с user_id, отсутствующим в users.csv: {int(unknown_users.sum())}.")
        if not categories.empty and "category_id" in categories.columns:
            unknown_categories = ~offer_view["category_id"].isin(categories["category_id"])
            if unknown_categories.any():
                issues.append(f"Строк с category_id, отсутствующим в categories.csv: {int(unknown_categories.sum())}.")
            if "eligible" in categories.columns:
                eligible_map = categories.set_index("category_id")["eligible"].to_dict()
                eligible_flags = offer_view["category_id"].map(eligible_map)
                bad = eligible_flags.isna() | (pd.to_numeric(eligible_flags, errors="coerce") != 1)
                if bad.any():
                    issues.append(f"Назначений в неeligible-категориях: {int(bad.sum())}.")
            if "r_max_pct" in categories.columns:
                max_map = categories.set_index("category_id")["r_max_pct"].to_dict()
                max_rate = offer_view["category_id"].map(max_map)
                bad = offer_view["rate_pct"] > pd.to_numeric(max_rate, errors="coerce")
                if bad.any():
                    issues.append(f"Ставок выше r_max_pct категории: {int(bad.sum())}.")

        if issues:
            for issue in issues:
                st.error(issue)
        else:
            st.success("Доступные базовые проверки пройдены. Это не заменяет официальный check_submission.py.")

        st.markdown("#### Назначения по категориям")
        cat_key = "category_name" if "category_name" in offer_view.columns else "category_id"
        top = offer_view.groupby(cat_key, as_index=False).size().sort_values("size", ascending=False).head(10)
        fig = px.bar(
            top, x="size", y=cat_key, orientation="h",
            title="Топ категорий по числу назначений",
            color="size", color_continuous_scale=[PASTEL_PINK_SOFT, PASTEL_PINK, PASTEL_PINK_DEEP],
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(pastel(fig), width="stretch")

        submission_export = offer_view[["user_id", "category_id", "rate_pct"]].copy()
        st.download_button(
            "Скачать submission.csv",
            submission_export.to_csv(index=False).encode("utf-8-sig"),
            "submission.csv",
            "text/csv",
            width="stretch",
        )
        st.dataframe(offer_view.head(1000), width="stretch", hide_index=True)
    else:
        st.info("Итоговый submission.csv пока не передан. Раздел автоматически подхватит его из output/ или data/processed/ после появления файла.")


# ===========================================================================
# 3. UPLIFT ANALYTICS
# ===========================================================================
elif page == "Uplift Analytics":
    st.subheader("Результаты uplift-аналитики · этап 3")
    st.caption("Агрегированные результаты эксперимента: эффект по категориям, ставкам и клиентским сегментам.")

    cat_df = stage3["category"].copy()
    rate_df = stage3["rate"].copy()
    seg_df = stage3["segment"].copy()
    econ_df = stage3["economics"].copy()

    # Приведение типов и названий полей к ожидаемому виду
    for df, cols in [(cat_df, ["category_id", "control_avg", "treatment_avg", "uplift_pct", "m_c"]),
                     (rate_df, ["rate_pct", "uplift_pct"]),
                     (seg_df, ["control_avg", "treatment_avg", "uplift_pct"]),
                     (econ_df, ["category_id", "cashback_cost", "bank_profit", "roi"])]:
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    # Сегменты и категории из фактически загруженных таблиц
    available_segments = ["mass", "affluent", "premium"]
    for df in (cat_df, rate_df, econ_df, seg_df):
        if "segment" in df.columns:
            vals = df["segment"].dropna().astype(str).unique().tolist()
            if vals:
                available_segments = sorted(set(available_segments).intersection(vals) or set(vals))
                break
    selected_stage3_segments = st.multiselect(
        "Сегмент клиентов", available_segments, default=available_segments, key="stage3_segments",
        help="Сегментный фильтр применяется к тем таблицам, в которых аналитик передал колонку segment."
    )

    cat_labels = []
    for df in (cat_df, econ_df):
        if "name" in df.columns:
            cat_labels.extend(df["name"].dropna().astype(str).unique().tolist())
    cat_labels = sorted(set(cat_labels))
    selected_stage3_categories = st.multiselect(
        "Категории", cat_labels, default=cat_labels, key="stage3_categories",
        help="Фильтр категорий применяется к графикам uplift и ROI."
    )

    # Общая логика: фильтры боковой панели и локальные фильтры Uplift Analytics
    # работают совместно (пересечение выбранных значений). Агрегаты фильтруются
    # только по тем полям, которые реально присутствуют в исходной таблице.
    sidebar_segment_norm = {str(value).strip().lower() for value in selected_segments}
    local_segment_norm = {str(value).strip().lower() for value in selected_stage3_segments}
    active_segment_norm = sidebar_segment_norm.intersection(local_segment_norm)
    selected_category_ids = set(selected_categories)
    selected_rate_values = set(selected_rates)
    selected_month_values = set(selected_months)

    category_name_to_id = {}
    if {"category_id", "category_name"}.issubset(categories.columns):
        category_name_to_id = dict(zip(categories["category_name"].astype(str), categories["category_id"]))
    selected_category_names = set(selected_stage3_categories)
    local_category_ids = {category_name_to_id[name] for name in selected_category_names if name in category_name_to_id}
    active_category_ids = selected_category_ids.intersection(local_category_ids) if selected_category_names else selected_category_ids

    def apply_segment_filter(df):
        if df.empty:
            return df
        segment_col = "segment" if "segment" in df.columns else ("segment_id" if "segment_id" in df.columns else None)
        if segment_col:
            return df[df[segment_col].astype(str).str.strip().str.lower().isin(active_segment_norm)].copy()
        return df.copy()

    def apply_category_filter(df):
        if df.empty:
            return df
        if "category_id" in df.columns:
            return df[pd.to_numeric(df["category_id"], errors="coerce").isin(active_category_ids)].copy()
        if "name" in df.columns and selected_stage3_categories:
            return df[df["name"].astype(str).isin(selected_stage3_categories)].copy()
        return df.copy()

    def apply_rate_filter(df):
        if df.empty:
            return df
        rate_col = "rate_pct" if "rate_pct" in df.columns else ("rate" if "rate" in df.columns else None)
        if rate_col:
            return df[pd.to_numeric(df[rate_col], errors="coerce").isin(selected_rate_values)].copy()
        return df.copy()

    def apply_period_filter(df):
        if df.empty or "month" not in df.columns:
            return df
        return df[df["month"].astype(str).str.slice(0, 7).isin(selected_month_values)].copy()


    def apply_all_sidebar_filters(df):
        return apply_period_filter(apply_rate_filter(apply_category_filter(apply_segment_filter(df))))



    cat_view = apply_all_sidebar_filters(apply_category_filter(cat_df))
    rate_view = apply_all_sidebar_filters(rate_df)
    seg_view = apply_all_sidebar_filters(seg_df)
    econ_view = apply_all_sidebar_filters(apply_category_filter(econ_df))

    expected_files = ["uplift_by_category.csv", "uplift_by_rate.csv", "uplift_by_segment.csv", "economics_by_category.csv"]
    missing = [name for name, key in zip(expected_files, ["category", "rate", "segment", "economics"]) if stage3[key].empty]
    if missing:
        st.warning("Не найдены файлы этапа 3: " + ", ".join(missing) + ". Поместите их в data/uplift_results/. Графики появятся автоматически после добавления файлов.")

    # Инсайты, заданные аналитиком
    insight_cols = st.columns(3)
    insight_cols[0].metric("Рекомендуемый диапазон ставки", "3–5%")
    insight_cols[1].metric("Топ-категорий по ROI", "5")
    insight_cols[2].metric("Категорий не предлагать", "4")
    with st.expander("Ключевые выводы аналитика", expanded=True):
        st.markdown("**Топ-5 по ROI:** Цифровые сервисы (14), Красота (18), Одежда (17), Развлечения (20), Путешествия (22).")
        st.markdown("**Ставка:** оптимальный диапазон — 3–5%; при дальнейшем повышении предельный uplift снижается.")
        st.markdown("**Не предлагать:** ЖКХ (12), АЗС (4), Платные дороги (8), Общ. транспорт (10) — отрицательный ROI.")

    st.markdown("### 1. Uplift по категориям")
    if not cat_view.empty and {"name", "uplift_pct"}.issubset(cat_view.columns):
        category_palette = ["#C9CDD2", "#F3D98B", "#E9A6BF", "#9CCDB5", "#D8C6E8", "#F2C6A8"]
        cat_view["_bar_color"] = cat_view["uplift_pct"].apply(get_sign_color)
        fig = go.Figure(go.Bar(x=cat_view["name"], y=cat_view["uplift_pct"], marker_color=cat_view["_bar_color"],
                               customdata=cat_view[[c for c in ["category_id", "control_avg", "treatment_avg", "m_c"] if c in cat_view.columns]],
                               hovertemplate="%{x}<br>Uplift: %{y:.2f}%<extra></extra>"))
        fig.update_layout(title="Uplift по категориям", xaxis_title="Категория", yaxis_title="Uplift, %")
        fig.add_hline(y=0, line_color=NEUTRAL, line_width=1)
        st.plotly_chart(pastel(fig), width="stretch")
    elif cat_df.empty:
        st.info("Ожидается uplift_by_category.csv с колонками category_id, name, control_avg, treatment_avg, uplift_pct, m_c.")
    else:
        st.error("В uplift_by_category.csv должны присутствовать колонки name и uplift_pct.")

    st.markdown("### 2. Зависимость uplift от ставки")
    if not rate_view.empty and {"rate_pct", "uplift_pct"}.issubset(rate_view.columns):
        rate_view = rate_view.sort_values("rate_pct")
        fig = go.Figure(go.Scatter(x=rate_view["rate_pct"], y=rate_view["uplift_pct"], mode="lines+markers",
                                   line=dict(color=PASTEL_PINK_DEEP, width=3), marker=dict(size=10, color=BUTTER_YELLOW, line=dict(color=PASTEL_PINK_DEEP, width=2)),
                                   hovertemplate="Ставка: %{x}%<br>Uplift: %{y:.2f}%<extra></extra>"))
        fig.add_vrect(x0=3, x1=5, fillcolor=BUTTER_YELLOW, opacity=.38, line_width=0, annotation_text="Рекомендуемый диапазон 3–5%", annotation_position="top left")
        fig.update_layout(title="Uplift в зависимости от ставки", xaxis_title="Ставка кешбэка, %", yaxis_title="Uplift, %", xaxis=dict(tickmode="array", tickvals=[1, 2, 3, 5, 7, 10]))
        st.plotly_chart(pastel(fig), width="stretch")
    elif rate_df.empty:
        st.info("Ожидается uplift_by_rate.csv с колонками rate_pct и uplift_pct.")

    st.markdown("### 3. ROI по категориям")
    if not econ_view.empty and {"name", "roi"}.issubset(econ_view.columns):
        roi_palette = ["#C9CDD2", "#F3D98B", "#E9A6BF", "#9CCDB5", "#D8C6E8", "#F2C6A8"]
        econ_view["_bar_color"] = econ_view["roi"].apply(get_sign_color)
        fig = go.Figure(go.Bar(x=econ_view["name"], y=econ_view["roi"], marker_color=econ_view["_bar_color"],
                               hovertemplate="%{x}<br>ROI: %{y:.2f}%<extra></extra>"))
        fig.update_layout(title="ROI по категориям", xaxis_title="Категория", yaxis_title="ROI, %")
        fig.add_hline(y=0, line_color=NEUTRAL, line_width=1)
        st.plotly_chart(pastel(fig), width="stretch")
        if {"name", "roi"}.issubset(econ_view.columns):
            st.dataframe(econ_view.sort_values("roi", ascending=False), width="stretch", hide_index=True)
    elif econ_df.empty:
        st.info("Ожидается economics_by_category.csv с колонками category_id, name, cashback_cost, bank_profit, roi.")

    st.markdown("### 4. Uplift по сегментам")
    if not seg_view.empty and {"segment", "uplift_pct"}.issubset(seg_view.columns):
        segment_palette = SEGMENT_COLORS
        seg_view["_bar_color"] = seg_view["segment"].astype(str).str.lower().map(segment_palette).fillna(NEUTRAL)
        fig = go.Figure(go.Bar(x=seg_view["segment"], y=seg_view["uplift_pct"], marker_color=seg_view["_bar_color"],
                               hovertemplate="Сегмент: %{x}<br>Uplift: %{y:.2f}%<extra></extra>"))
        fig.update_layout(title="Uplift по клиентским сегментам", xaxis_title="Сегмент", yaxis_title="Uplift, %")
        fig.add_hline(y=0, line_color=NEUTRAL, line_width=1)
        st.plotly_chart(pastel(fig), width="stretch")
    elif seg_df.empty:
        st.info("Ожидается uplift_by_segment.csv с колонками segment, control_avg, treatment_avg, uplift_pct.")

    # Честно обозначаем ограничение схемы: агрегаты без segment не могут пересчитываться фильтром сегмента.
    no_segment = [filename for filename, df in [("uplift_by_category.csv", cat_df), ("uplift_by_rate.csv", rate_df), ("economics_by_category.csv", econ_df)] if not df.empty and "segment" not in df.columns]
    # Показываем предупреждение только если пользователь действительно выбрал подмножество сегментов.
    # При выборе всех сегментов агрегаты без segment остаются корректными общими данными.
    if no_segment and set(selected_stage3_segments) != set(available_segments):
        st.warning("Фильтр сегмента не может менять данные в " + ", ".join(no_segment) + ": в этих таблицах нет колонки segment. Они показывают общий агрегат. Для сегментной фильтрации аналитик должен добавить segment и отдельные строки mass / affluent / premium в эти CSV.")

    if not all(stage3[k].empty for k in stage3):
        with st.expander("Проверить исходные таблицы этапа 3"):
            for title, key in [("Uplift по категориям", "category"), ("Uplift по ставкам", "rate"), ("Uplift по сегментам", "segment"), ("Экономика по категориям", "economics")]:
                if not stage3[key].empty:
                    st.markdown(f"**{title}**")
                    st.dataframe(stage3[key], width="stretch", hide_index=True)


# ===========================================================================
# 4. OPTIMIZATION & ECONOMICS
# ===========================================================================
elif page == "Optimization & Economics":
    st.subheader("Оптимизация и экономика")

    st.markdown("### Pareto frontier")
    if not pareto.empty and {"coverage", "expected_profit"}.issubset(pareto.columns):
        p = pareto.copy()
        if "is_selected" in p.columns:
            p["is_selected"] = pd.to_numeric(p["is_selected"], errors="coerce").fillna(0).astype(int)
            p["point_status"] = np.where(p["is_selected"] == 1, "Выбранное решение", "Другие точки")
            fig = px.scatter(
                p, x="coverage", y="expected_profit", color="point_status",
                symbol="method" if "method" in p.columns else None,
                hover_data=[c for c in ["method", "budget_cost", "is_selected"] if c in p.columns],
                title="Pareto: покрытие vs квартальная прибыль",
                color_discrete_sequence=[PASTEL_PINK_DEEP, PASTEL_PINK_SOFT],
            )
            fig.update_traces(marker=dict(size=12, line=dict(color=PASTEL_PINK_DEEP, width=1)))
        else:
            fig = px.scatter(
                p, x="coverage", y="expected_profit",
                color="method" if "method" in p.columns else None,
                hover_data=[c for c in ["method", "budget_cost"] if c in p.columns],
                title="Pareto: покрытие vs квартальная прибыль",
                color_discrete_sequence=PASTEL_SEQUENCE,
            )
            fig.update_traces(marker=dict(size=12))
        st.plotly_chart(pastel(fig), width="stretch")
        st.caption("expected_profit в pareto.csv — за квартал; выбранные решения отмечены is_selected = 1.")
        st.dataframe(p, width="stretch", hide_index=True)
    else:
        st.info("Ожидается pareto.csv с колонками method, coverage, expected_profit, budget_cost, is_selected.")

    st.markdown("### Сравнение методов оптимизации")
    if not comparison.empty:
        comp = comparison.copy()
        profit_col = "expected_profit" if "expected_profit" in comp.columns else None
        cost_col = "budget_cost" if "budget_cost" in comp.columns else (
            "budget_used" if "budget_used" in comp.columns else None)

        if profit_col:
            n_methods = comp["method"].nunique() if "method" in comp.columns else 1
            if n_methods >= 2:
                best = comp.sort_values(profit_col, ascending=False).iloc[0]
                k = st.columns(3)
                k[0].metric("Лучший метод", str(best.get("method", "—")))
                k[1].metric("Ожидаемая прибыль / квартал", money(best[profit_col]))
                k[2].metric("Стоимость кешбэка", money(best[cost_col]) if cost_col else "—")

                fig = px.bar(
                    comp, x="method", y=profit_col,
                    title="Greedy vs MILP: квартальная прибыль",
                    color="method", color_discrete_sequence=PASTEL_SEQUENCE,
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(pastel(fig), width="stretch")

                if cost_col:
                    fig = px.bar(
                        comp, x="method", y=cost_col,
                        title="Квартальная стоимость кешбэка",
                        color="method", color_discrete_sequence=PASTEL_SEQUENCE,
                    )
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(pastel(fig), width="stretch")

                if "coverage" in comp.columns:
                    fig = px.bar(
                        comp, x="method", y="coverage",
                        title="Покрытие клиентов",
                        color="method", color_discrete_sequence=PASTEL_SEQUENCE,
                    )
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(pastel(fig), width="stretch")

                st.dataframe(comp, width="stretch", hide_index=True)
            else:
                best = comp.iloc[0]
                k = st.columns(2)
                k[0].metric("Выбранный метод", str(best.get("method", "—")))
                k[1].metric("Ожидаемая прибыль / квартал", money(best[profit_col]))
                st.caption("В файле присутствует только один метод — сравнение Greedy/MILP недоступно.")
                st.dataframe(comp, width="stretch", hide_index=True)
        else:
            st.info("В optimization_comparison.csv ожидается expected_profit.")
    else:
        st.info("Ожидается optimization_comparison.csv. Пока файл не передан — блок скрыт.")
    st.caption(
        "Важно: BI проверяет ограничения итогового submission.csv. Чтобы отдельно доказать, "
        "что и Greedy, и MILP соблюдают ограничения, нужны два отдельных файла назначений "
        "(например, submission_greedy.csv и submission_milp.csv). Сводной таблицы метрик недостаточно."
    )

    if not segment_offers.empty:
        st.markdown("### Выбранные условия по сегментам")
        st.dataframe(filter_frame(segment_offers), width="stretch", hide_index=True)

    st.markdown("### Экономика кампании")
    st.caption(
        "Формулы: expected_extra_volume = uplift × base_volume; "
        "cashback_cost = base_volume × rate_pct / 100 × 3; "
        "bank_margin = (base_volume + expected_extra_volume) × m_c − cashback_cost. "
        "В текущей ML-модели cate_pred — абсолютный прирост оборота в рублях, "
        "поэтому uplift = cate_pred / monthly_base."
    )

    # Экономика полного submission не зависит от фильтров интерфейса.
    economics_all = pd.DataFrame()
    if not submission.empty and not uplift.empty and not monthly_base.empty:
        keys = ["user_id", "category_id", "rate_pct"]
        u = uplift.copy()
        agg = {"cate_pred": "mean"}
        if "m_c" in u.columns:
            agg["m_c"] = "first"
        u = u.groupby(keys, as_index=False).agg(agg)

        economics_all = submission[keys].drop_duplicates().merge(u, on=keys, how="left")
        economics_all = economics_all.merge(
            monthly_base[["user_id", "category_id", "monthly_base"]].drop_duplicates(
                ["user_id", "category_id"]
            ),
            on=["user_id", "category_id"], how="left",
        )
        if "m_c" not in economics_all.columns:
            economics_all = economics_all.merge(
                categories[["category_id", "m_c"]].drop_duplicates("category_id"),
                on="category_id", how="left",
            )
        elif not categories.empty:
            economics_all = economics_all.merge(
                categories[["category_id", "m_c"]].drop_duplicates("category_id"),
                on="category_id", how="left", suffixes=("", "_category"),
            )
            economics_all["m_c"] = economics_all["m_c"].fillna(economics_all.get("m_c_category"))

        if not user_segments.empty:
            economics_all = economics_all.merge(user_segments, on="user_id", how="left")
        if "category_name" not in economics_all.columns and "category_name" in category_dim.columns:
            economics_all = economics_all.merge(
                category_dim[["category_id", "category_name"]].drop_duplicates("category_id"),
                on="category_id", how="left",
            )

        economics_all["monthly_base"] = pd.to_numeric(
            economics_all["monthly_base"], errors="coerce"
        ).fillna(0).clip(lower=0)
        economics_all["cate_pred"] = pd.to_numeric(economics_all["cate_pred"], errors="coerce")
        economics_all["m_c"] = pd.to_numeric(economics_all["m_c"], errors="coerce")
        economics_all["m_c"] = np.where(economics_all["m_c"] > 1, economics_all["m_c"] / 100, economics_all["m_c"])
        economics_all["base_volume"] = economics_all["monthly_base"]
        economics_all["uplift_rate"] = np.where(
            economics_all["base_volume"] > 0,
            economics_all["cate_pred"] / economics_all["base_volume"],
            np.nan,
        )
        # cate_pred — абсолютный CATE; uplift_rate * base_volume эквивалентен ему.
        economics_all["expected_extra_volume"] = np.where(
            economics_all["base_volume"] > 0,
            economics_all["uplift_rate"] * economics_all["base_volume"],
            economics_all["cate_pred"],
        )
        economics_all["cashback_cost"] = (
            economics_all["base_volume"] * economics_all["rate_pct"] / 100 * 3
        )
        economics_all["bank_margin"] = (
            (economics_all["base_volume"] + economics_all["expected_extra_volume"])
            * economics_all["m_c"] - economics_all["cashback_cost"]
        )
        economics_all["margin_status"] = np.where(
            economics_all["bank_margin"] >= 0,
            "Маржа неотрицательная", "Кешбэк съедает маржу"
        )

    if not economics_all.empty:
        econ_view = filter_frame(economics_all)
        matched = econ_view.dropna(subset=["cate_pred", "m_c"]) if not econ_view.empty else econ_view
        if not matched.empty:
            negative = int((matched["bank_margin"] < 0).sum())
            metrics = st.columns(4)
            metrics[0].metric("Дополнительный оборот", money(matched["expected_extra_volume"].sum()))
            metrics[1].metric("Кешбэк за 3 месяца", money(matched["cashback_cost"].sum()))
            metrics[2].metric("Банковская маржа", money(matched["bank_margin"].sum()))
            metrics[3].metric("Отрицательная маржа", number(negative))
            if negative:
                st.error(f"{negative} назначений имеют отрицательную маржу: кешбэк съедает вклад в маржу.")
            else:
                st.success("Отрицательных назначений в выбранной выборке нет.")

            st.markdown("#### Бизнес-обоснование выбранных ставок")
            cat_col = "category_name" if "category_name" in matched.columns else "category_id"
            business = matched.groupby([cat_col, "rate_pct"], as_index=False).agg(
                clients=("user_id", "nunique"),
                mc=("m_c", "mean"),
                uplift=("uplift_rate", "mean"),
                extra_volume=("expected_extra_volume", "sum"),
                cashback=("cashback_cost", "sum"),
                margin=("bank_margin", "sum"),
            )
            business["m_c, %"] = business["mc"] * 100
            business["uplift, %"] = business["uplift"] * 100
            business = business.rename(columns={
                cat_col: "Категория", "rate_pct": "Ставка, %",
                "clients": "Клиенты", "extra_volume": "Доп. оборот, ₽",
                "cashback": "Кешбэк за 3 мес., ₽", "margin": "Маржа банка, ₽",
            })
            business = business[[
                "Категория", "Ставка, %", "Клиенты", "m_c, %", "uplift, %",
                "Доп. оборот, ₽", "Кешбэк за 3 мес., ₽", "Маржа банка, ₽"
            ]]
            st.dataframe(business, width="stretch", hide_index=True)
            # Кешбэк-ставка — дискретная переменная: окрашиваем ставки разными пастельными оттенками.
            rate_palette = ["#C9CDD2", "#F3D98B", "#E9A6BF", "#9CCDB5", "#D8C6E8", "#F2C6A8"]
            rate_labels = sorted(pd.to_numeric(business["Ставка, %"], errors="coerce").dropna().unique().tolist())
            rate_color_map = {str(rate): rate_palette[i % len(rate_palette)] for i, rate in enumerate(rate_labels)}
            business["Ставка"] = pd.to_numeric(business["Ставка, %"], errors="coerce").map(lambda v: str(v) if pd.notna(v) else "—")
            fig = px.bar(
                business, x="Маржа банка, ₽", y="Категория",
                color="Ставка", orientation="h",
                title="Банковская маржа по категории и ставке",
                color_discrete_map=rate_color_map,
            )
            st.plotly_chart(pastel(fig), width="stretch")

            detail = [
                c for c in [
                    "user_id", "segment_id", "category_id", "category_name",
                    "rate_pct", "base_volume", "uplift_rate",
                    "expected_extra_volume", "m_c", "cashback_cost",
                    "bank_margin", "margin_status"
                ] if c in econ_view.columns
            ]
            st.markdown("#### Детализация назначений")
            st.dataframe(econ_view[detail].head(2000), width="stretch", hide_index=True)
            if len(matched) < len(econ_view):
                st.warning(f"Для {len(econ_view) - len(matched)} назначений нет прогноза CATE или m_c.")
        else:
            st.warning("Нет сопоставленных прогнозов CATE и m_c для выбранных назначений.")
    else:
        st.info("Для экономики нужны submission.csv, monthly_base.parquet, uplift.parquet и categories.csv.")

    st.markdown("### Проверка ограничений и бюджета")
    rules = offer_rules or {}
    max_categories = int(rules.get("max_categories_per_client_month", 3))
    allowed_rates = set(rules.get("rate_grid_pct", sorted(ALLOWED_RATES)))
    errors = []

    if not submission.empty:
        if submission.duplicated(["user_id", "category_id"]).any():
            errors.append("Повторяются пары user_id–category_id.")
        if (submission.groupby("user_id").size() > max_categories).any():
            errors.append(f"Есть клиенты более чем с {max_categories} категориями.")
        if not submission["rate_pct"].isin(allowed_rates).all():
            errors.append("Есть ставки вне допустимой сетки.")
        if not users.empty and not submission["user_id"].isin(users["user_id"]).all():
            errors.append("Есть user_id, отсутствующие в users.csv.")
        if not categories.empty:
            checked = submission.merge(
                categories[["category_id", "eligible", "r_max_pct"]],
                on="category_id", how="left"
            )
            if checked["eligible"].isna().any() or (checked["eligible"] != 1).any():
                errors.append("Есть категории с eligible != 1 или неизвестные категории.")
            if (checked["rate_pct"] > checked["r_max_pct"]).any():
                errors.append("Есть ставки выше r_max_pct.")
    else:
        st.info("submission.csv пока не загружен — проверить ограничения назначений нельзя.")

    if not economics_all.empty and (economics_all["bank_margin"].dropna() < 0).any():
        errors.append(
            f"Отрицательная банковская маржа у {int((economics_all['bank_margin'] < 0).sum())} назначений."
        )

    if not monthly_base.empty:
        full_budget = monthly_base["monthly_base"].fillna(0).clip(lower=0).sum() * 3 * budget_share
    else:
        full_budget = quarterly_budget

    if not offer_view_all.empty and "budget_cost" in offer_view_all.columns:
        budget_used_all = offer_view_all["budget_cost"].sum(min_count=1)
    else:
        budget_used_all = 0.0 if submission.empty else np.nan

    budget_metrics = st.columns(4)
    budget_metrics[0].metric("База / месяц", money(monthly_turnover))
    budget_metrics[1].metric("Лимит 0,25% / 3 мес.", money(full_budget))
    budget_metrics[2].metric("Стоимость всех предложений", money(budget_used_all))
    budget_metrics[3].metric(
        "Использование бюджета",
        f"{budget_used_all / full_budget:.1%}"
        if pd.notna(budget_used_all) and pd.notna(full_budget) and full_budget > 0 else "—"
    )
    if pd.notna(budget_used_all) and pd.notna(full_budget):
        if budget_used_all > full_budget + 1e-8:
            errors.append("Суммарная стоимость всех предложений превышает бюджет 0,25%.")
        else:
            st.success("Общая стоимость всех предложений укладывается в бюджет 0,25%.")

    if errors:
        st.error("Проверка обнаружила нарушения:")
        for error in errors:
            st.write(f"• {error}")
    elif not submission.empty:
        st.success("Назначения проходят проверку ограничений, бюджета и банковской маржи.")



st.divider()
st.caption("BI-модуль является аналитической витриной. Официальную проверку сдачи выполняет check_submission.py; панель не заменяет валидатор.")
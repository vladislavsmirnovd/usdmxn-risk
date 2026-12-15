"""Interactive dashboard for the USD/MXN project.

Run after `make all` (it reads data/processed/ and report/tables/):
    make app          # or: .venv/bin/streamlit run app/dashboard.py

Everything on screen is recomputed from the pipeline outputs with the same
functions the pipeline uses (src/), so the defaults reproduce the report and
every slider shows what changes when an assumption changes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from scipy.special import xlogy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest import positions, random_sign_positions  # noqa: E402
from src.common import PROCESSED, TAB, load_config, perf_stats, sharpe  # noqa: E402
from src.tests_stats import binom_tests, bootstrap_sharpe, dm_test  # noqa: E402
from src.var import historical_var, std_t_es, std_t_quantile  # noqa: E402
from src.var_backtest import christoffersen, kupiec_pof  # noqa: E402
from src.volatility import qlike  # noqa: E402

st.set_page_config(page_title="USD/MXN risk lab", page_icon="📉", layout="wide")

# ---------------------------------------------------------------- language

lang = st.sidebar.radio("Language / Язык", ["English", "Русский"], horizontal=True)
RU = lang == "Русский"


def T(en: str, ru: str) -> str:
    return ru if RU else en


# ---------------------------------------------------------------- data

REQUIRED = ["fx.parquet", "direction_preds.parquet", "vol_forecasts.parquet", "var_es.parquet", "chosen_var_model.txt"]
missing = [f for f in REQUIRED if not (PROCESSED / f).exists()]
if missing:
    st.error(T("Pipeline outputs not found: run `make all` first (needs BANXICO_TOKEN in .env). Missing: ",
               "Нет результатов пайплайна: сначала запусти `make all` (нужен BANXICO_TOKEN в .env). Не хватает: ")
             + ", ".join(missing))
    st.stop()


@st.cache_data
def load():
    cfg = load_config()
    fx = pd.read_parquet(PROCESSED / "fx.parquet")
    pred = pd.read_parquet(PROCESSED / "direction_preds.parquet")
    fc = pd.read_parquet(PROCESSED / "vol_forecasts.parquet")
    var = pd.read_parquet(PROCESSED / "var_es.parquet")
    chosen = (PROCESSED / "chosen_var_model.txt").read_text().strip()
    tabs = {n: pd.read_csv(TAB / f"{n}.csv") for n in
            ["a4_conclusion", "b1_vol_eval_r2", "b3_var_backtest", "b4_vol_target"] if (TAB / f"{n}.csv").exists()}
    gp = pd.read_csv(PROCESSED / "garch_params.csv", parse_dates=["date"]) if (PROCESSED / "garch_params.csv").exists() else None
    return cfg, fx, pred, fc, var, chosen, tabs, gp


cfg, fx, pred, fc, var_store, CHOSEN, TABLES, GPARAMS = load()
X = 100 * fx["ret"]                                  # % per day, + = peso weaker
VOL_MODELS = list(fc.index.get_level_values("model").unique())
EVAL_IDX = fc.xs("GARCH", level="model").index
STRESS = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in cfg["stress_windows"].items()}
COLORS = {"naive": "#8c8c8c", "logit": "#1f6fb4", "lgbm": "#d6452f", "EWMA": "#8c6bb1", "GARCH": "#d6452f",
          "GJR-GARCH": "#e69f00", "HAR": "#1f6fb4", "LightGBM": "#2a9d8f"}
STRESS_FILL = ["rgba(244,165,130,0.30)", "rgba(146,197,222,0.35)", "rgba(194,165,207,0.35)"]
TD = cfg["data"]["trading_days"]

# ---------------------------------------------------------------- sidebar

st.sidebar.markdown("### " + T("Evaluation period", "Период оценки"))
presets = {T("Full 2015+", "Весь 2015+"): (EVAL_IDX.min(), EVAL_IDX.max())}
for name, (a, b) in STRESS.items():
    presets[name + T(" ±3 months", " ±3 месяца")] = (max(a - pd.DateOffset(months=3), EVAL_IDX.min()),
                                                    min(b + pd.DateOffset(months=3), EVAL_IDX.max()))
presets[T("Custom", "Свой")] = None
preset = st.sidebar.selectbox(T("Preset", "Пресет"), list(presets))
if presets[preset] is None:
    years = sorted(EVAL_IDX.year.unique())
    y0, y1 = st.sidebar.select_slider(T("Years", "Годы"), options=years, value=(years[0], years[-1]))
    START, END = pd.Timestamp(f"{y0}-01-01"), pd.Timestamp(f"{y1}-12-31")
else:
    START, END = presets[preset]
st.sidebar.caption(f"{START.date()} → {END.date()}")
st.sidebar.markdown("---")
st.sidebar.markdown(T(
    "All numbers are recomputed live from the pipeline outputs with the project's own functions. "
    "Defaults reproduce the report.",
    "Все цифры пересчитываются на лету из результатов пайплайна функциями самого проекта. "
    "Значения по умолчанию совпадают с отчётом."))
st.sidebar.caption(T("Data: Banxico FIX (SF43718), TIIE 28d, FRED, yfinance. Walk-forward, out-of-sample 2015+.",
                     "Данные: Banxico FIX (SF43718), TIIE 28d, FRED, yfinance. Walk-forward, вне выборки 2015+."))


def in_period(obj):
    return obj[(obj.index >= START) & (obj.index <= END)]


# ---------------------------------------------------------------- chart helpers

def base_fig(height=420, title=None, ytitle=None):
    fig = go.Figure()
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=10),
                      title=title, yaxis_title=ytitle, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0))
    return fig


def shade(fig, x0=None, x1=None, row=None, col=None):
    x0, x1 = x0 or START, x1 or END
    for i, (name, (a, b)) in enumerate(STRESS.items()):
        if b < x0 or a > x1:
            continue
        kw = dict(row=row, col=col) if row else {}
        fig.add_vrect(x0=a, x1=b, fillcolor=STRESS_FILL[i % 3], line_width=0, layer="below",
                      annotation_text=name if not row or row == 1 else None, annotation_position="top left",
                      annotation_font_size=10, **kw)


def pct(x, d=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def num(x, d=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def pval_badge(p, alpha=0.05):
    if p is None or not np.isfinite(p):
        return "—"
    return f"{p:.3f} {'✅' if p > alpha else '❌'}"


# ---------------------------------------------------------------- header

st.title(T("USD/MXN risk lab", "USD/MXN: лаборатория риска"))
st.markdown(T(
    "**Can a model call tomorrow's peso direction? No.** **Can it forecast peso risk and set a limit from it? Yes.** "
    "Move the controls and watch every result update.",
    "**Можно ли угадать, куда завтра пойдёт песо? Нет.** **Можно ли спрогнозировать риск песо и поставить по нему лимит? Да.** "
    "Двигай ползунки и смотри, как меняется каждый результат."))

tab_over, tab_a, tab_vol, tab_var, tab_vt, tab_lim, tab_learn = st.tabs([
    T("🏠 Overview", "🏠 Обзор"),
    T("🎯 A · Direction", "🎯 A · Направление"),
    T("🌊 B1 · Volatility", "🌊 B1 · Волатильность"),
    T("🛡️ B2–B3 · VaR", "🛡️ B2–B3 · VaR"),
    T("⚖️ B4 · Vol targeting", "⚖️ B4 · Таргетинг волатильности"),
    T("🚦 B5 · Limits", "🚦 B5 · Лимиты"),
    T("📚 Metrics explained", "📚 Что значат метрики"),
])

# ================================================================= OVERVIEW
with tab_over:
    r = in_period(fx["ret"])
    c = st.columns(5)
    c[0].metric(T("FIX days in period", "Дней FIX в периоде"), f"{len(r):,}")
    c[1].metric(T("USD/MXN move", "Изменение USD/MXN"), pct(np.exp(r.sum()) - 1),
                help=T("Positive = peso weaker", "Плюс = песо ослаб"))
    c[2].metric(T("Annual volatility", "Годовая волатильность"), pct(r.std() * np.sqrt(TD)))
    c[3].metric(T("Skew / excess kurtosis", "Асимметрия / эксцесс"), f"{r.skew():+.2f} / {r.kurt():.1f}",
                help=T("Positive skew: big moves are peso sell-offs. Kurtosis > 0: fat tails.",
                       "Положительная асимметрия: крупные движения — это обвалы песо. Эксцесс > 0: толстые хвосты."))
    c[4].metric(T("Carry, long USD", "Керри для лонга USD"), pct(in_period(fx["carry"]).mean() * TD),
                help=T("Holding USD vs MXN costs the rate differential every day",
                       "Держать USD против MXN каждый день стоит разницы ставок"))

    left, right = st.columns([2, 1])
    with left:
        f = base_fig(380, T("USD/MXN FIX (pesos per dollar)", "USD/MXN FIX (песо за доллар)"))
        px_ = in_period(fx["fix"])
        f.add_trace(go.Scatter(x=px_.index, y=px_.values, line=dict(color="#1f6fb4", width=1.4), name="FIX"))
        shade(f)
        st.plotly_chart(f, width="stretch")
    with right:
        f = base_fig(380, T("Daily returns vs normal (days per bin)", "Дневные доходности vs нормальное (дней в корзине)"))
        rr = 100 * r
        cnt_, edges = np.histogram(rr, bins=60)
        mids, wid = (edges[1:] + edges[:-1]) / 2, edges[1] - edges[0]
        f.add_trace(go.Bar(x=mids, y=np.where(cnt_ > 0, cnt_, np.nan), width=wid, marker_color="#8c8c8c",
                           name=T("FIX returns", "доходности FIX")))
        g = np.linspace(edges[0], edges[-1], 300)
        f.add_trace(go.Scatter(x=g, y=stats.norm.pdf(g, rr.mean(), rr.std()) * len(rr) * wid,
                               name=T("normal", "нормальное"), line=dict(color="#d6452f")))
        f.update_layout(hovermode="closest", xaxis_title="% / day", yaxis_type="log", yaxis_dtick=1,
                        yaxis_range=[-0.4, np.log10(cnt_.max() * 2)])
        st.plotly_chart(f, width="stretch")
        st.caption(T("Log scale: the tails are far fatter than a normal distribution allows.",
                     "Логарифмическая шкала: хвосты намного толще, чем у нормального распределения."))

    st.markdown("#### " + T("Headline results (full 2015+ sample, from the report tables)",
                             "Главные результаты (вся выборка 2015+, из таблиц отчёта)"))
    k = st.columns(4)
    if "a4_conclusion" in TABLES:
        cc = TABLES["a4_conclusion"]
        n_edge = int((cc["verdict"] == "edge").sum())
        k[0].metric(T("Direction: combos with an edge", "Направление: комбинаций с эджем"), f"{n_edge} / {len(cc)}",
                    help=T("Edge = bootstrap, matched binomial and DM all significant after Bonferroni",
                           "Эдж = бутстрап, биномиальный тест и DM значимы после Бонферрони"))
    if "b1_vol_eval_r2" in TABLES:
        ev = TABLES["b1_vol_eval_r2"].set_index(TABLES["b1_vol_eval_r2"].columns[0])
        k[1].metric(T("Best vol model (QLIKE)", "Лучшая модель волатильности (QLIKE)"),
                    f"{ev.index[0]} · {ev.QLIKE.iloc[0]:.3f}")
    if "b3_var_backtest" in TABLES:
        vb = TABLES["b3_var_backtest"]
        rr_ = vb[vb.model == CHOSEN].set_index("exposure")
        k[2].metric(T("Chosen VaR model", "Выбранная модель VaR"), CHOSEN,
                    T(f"breaches USD {int(rr_.loc['long USD', 'breaches'])} · MXN {int(rr_.loc['long MXN', 'breaches'])} (≈30 exp.)",
                      f"пробои USD {int(rr_.loc['long USD', 'breaches'])} · MXN {int(rr_.loc['long MXN', 'breaches'])} (≈30 ожид.)"), delta_color="off", delta_arrow="off")
    if "b4_vol_target" in TABLES:
        vt_ = TABLES["b4_vol_target"].set_index(TABLES["b4_vol_target"].columns[0])
        k[3].metric(T("Max drawdown: fixed → targeted", "Макс. просадка: фикс. → таргет"),
                    f"{pct(vt_.max_drawdown.iloc[0])} → {pct(vt_.max_drawdown.iloc[1])}")

    st.markdown(T(
        """
**How to use this app.** Each tab is one stage of the pipeline. The sidebar sets the evaluation period for every tab
(try the COVID preset). The tabs:
* **A · Direction**: change the model, the confidence threshold, the costs and the execution delay, and watch the
  apparent Sharpe ratio of 0.75 fall apart.
* **B1 · Volatility**: compare the five volatility forecasts against realised moves and see the forecast-loss ranking.
* **B2–B3 · VaR**: pick a model, an exposure and a confidence level; breaches, Kupiec, Christoffersen and the Basel
  traffic light are recomputed.
* **B4 · Vol targeting**: change the target volatility and the leverage cap of the peso carry trade.
* **B5 · Limits**: turn a VaR model and a risk budget into a dollar position limit.
""",
        """
**Как пользоваться.** Каждая вкладка — это один этап пайплайна. Период оценки для всех вкладок задаётся в боковой
панели (попробуй пресет COVID). Вкладки:
* **A · Направление**: меняй модель, порог уверенности, издержки и задержку исполнения и смотри, как рассыпается
  кажущийся Sharpe 0,75.
* **B1 · Волатильность**: сравни пять прогнозов волатильности с реальными движениями и рейтинг по функции потерь.
* **B2–B3 · VaR**: выбери модель, позицию и уровень доверия; пробои, Kupiec, Christoffersen и светофор Базеля
  пересчитываются.
* **B4 · Таргетинг**: меняй целевую волатильность и потолок плеча для керри-трейда на песо.
* **B5 · Лимиты**: превращай модель VaR и риск-бюджет в лимит позиции в долларах.
"""))

# ================================================================= PART A
with tab_a:
    st.markdown(T(
        "Position decided at the FIX of day *t* (+1 long USD, −1 long MXN, 0 flat), held to the next FIX. "
        "P&L = position × next-day return + carry − costs × |change of position|.",
        "Позиция решается на фиксинге дня *t* (+1 лонг USD, −1 лонг MXN, 0 вне рынка) и держится до следующего фиксинга. "
        "P&L = позиция × доходность следующего дня + керри − издержки × |изменение позиции|."))
    c = st.columns(5)
    model = c[0].selectbox(T("Model", "Модель"), ["logit", "lgbm", "naive"],
                           format_func=lambda m: {"logit": "Logistic regression", "lgbm": "LightGBM",
                                                  "naive": T("Naive (base rate)", "Naive (базовая частота)")}[m])
    thr = c[1].slider(T("Threshold around 0.5", "Порог вокруг 0.5"), 0.0, 0.10, 0.02, 0.005,
                      help=T("Trade only if p > 0.5 + thr (long USD) or p < 0.5 − thr (long MXN)",
                             "Торгуем, только если p > 0.5 + порог (лонг USD) или p < 0.5 − порог (лонг MXN)"))
    cost = c[2].slider(T("Costs, bp per side", "Издержки, бп за сторону"), 0.0, 10.0, 3.0, 0.5)
    lag = c[3].selectbox(T("Execution delay", "Задержка исполнения"), [0, 1, 2],
                         format_func=lambda k: T(f"{k} day(s)", f"{k} дн."),
                         help=T("1 = the signal is traded at the next FIX, not the same one",
                                "1 = сигнал исполняется на следующем фиксинге, а не на том же"))
    with_carry = c[4].toggle(T("Include carry", "Учитывать керри"), True)

    pos_all = positions(pred[f"p_{model}"], thr)
    fwd_all = pred["fwd_ret"].shift(-lag)
    carry_all = pred["carry"] * (1.0 if with_carry else 0.0)
    pnl_all = (pos_all * fwd_all + pos_all * carry_all - cost / 1e4 * pos_all.diff().fillna(pos_all).abs()).dropna()
    pnl = in_period(pnl_all)
    pos = pos_all.reindex(pnl.index)
    fwd = fwd_all.reindex(pnl.index)
    car = carry_all.reindex(pnl.index)
    active = pos.abs().sum() > 0

    s = perf_stats(pnl, pos, fwd, TD)
    m = st.columns(7)
    m[0].metric("Sharpe", num(s["sharpe"]) if active else "—")
    m[1].metric(T("Return / yr", "Доходность / год"), pct(s["ann_return"]))
    m[2].metric(T("Vol / yr", "Волатильность / год"), pct(s["ann_vol"]))
    m[3].metric(T("Max drawdown", "Макс. просадка"), pct(s["max_drawdown"]))
    m[4].metric(T("Turnover / yr", "Оборот / год"), f"{s['turnover_ann']:.0f}×")
    m[5].metric(T("Hit rate", "Доля угаданных"), pct(s.get("hit_rate"), 1))
    m[6].metric(T("Days in market", "Дней в рынке"), pct(s.get("active_share"), 0))

    if not active:
        st.info(T("No trades with these settings (the naive model always says ≈0.5, so any threshold keeps it flat).",
                  "С такими настройками сделок нет (naive всегда выдаёт ≈0.5, поэтому любой порог держит его вне рынка)."))
    else:
        n_rand = 1000
        rng = np.random.default_rng(cfg["random_seed"])
        P = random_sign_positions(pos, n_rand, rng)
        dP = np.abs(np.diff(P, axis=1, prepend=0.0))
        rpnl = P * fwd.values + P * car.values - cost / 1e4 * dP
        rsr = rpnl.mean(axis=1) / rpnl.std(axis=1, ddof=1) * np.sqrt(TD)
        rank = float((rsr < s["sharpe"]).mean() * 100)
        bt = binom_tests(pos, fwd)
        boot = bootstrap_sharpe(pnl.values, cfg["backtest"]["block_length"], 500, cfg["random_seed"])
        n_tests = 9
        alpha_b = cfg["backtest"]["alpha"] / n_tests

        t1 = st.columns(4)
        t1[0].metric(T("Sharpe 95% CI (block bootstrap)", "95% интервал Sharpe (бутстрап)"),
                     f"[{boot['sr_lo']:.2f}; {boot['sr_hi']:.2f}]",
                     help=T("Stationary bootstrap, blocks of ~20 days, 500 draws", "Стационарный бутстрап, блоки ~20 дней, 500 повторов"))
        t1[1].metric(T("Rank among random strategies", "Место среди случайных стратегий"), f"{rank:.0f}%",
                     help=T("Same exposure and turnover, random direction", "Та же экспозиция и оборот, случайное направление"))
        t1[2].metric(T("Hit rate vs blind benchmark", "Угадывания vs «слепой» бенчмарк"),
                     f"{pct(bt['hit_rate'], 1)} vs {pct(bt['p0_matched'], 1)}",
                     help=T("Blind benchmark: same long/short mix, no skill", "Слепой бенчмарк: та же доля лонгов/шортов, без навыка"))
        t1[3].metric(T("Binomial p (matched)", "Биномиальный p (сопоставленный)"), f"{bt['p_binom_matched']:.4f}",
                     T(f"Bonferroni α = {alpha_b:.4f}", f"Бонферрони α = {alpha_b:.4f}"), delta_color="off", delta_arrow="off")
        edge = (bt["p_binom_matched"] < alpha_b) and (boot["p_boot"] < alpha_b)
        (st.success if edge else st.warning)(
            T("Verdict: significant after Bonferroni (bootstrap and binomial)." if edge else
              "Verdict: no evidence of an edge. The result does not survive the Bonferroni correction for 9 tries.",
              "Вывод: значимо после Бонферрони (бутстрап и биномиальный тест)." if edge else
              "Вывод: эджа нет. Результат не переживает поправку Бонферрони на 9 попыток."))

        f = base_fig(430, T("Cumulative P&L, % of notional", "Накопленный P&L, % от номинала"))
        cum_r = np.cumsum(rpnl, axis=1) * 100
        lo, hi = np.quantile(cum_r, 0.05, axis=0), np.quantile(cum_r, 0.95, axis=0)
        f.add_trace(go.Scatter(x=pnl.index, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=pnl.index, y=lo, fill="tonexty", fillcolor="rgba(140,140,140,0.25)", line=dict(width=0),
                               name=T("random strategies 5–95%", "случайные стратегии 5–95%")))
        bh = fwd + car                                   # always long USD, no trading after day 1
        f.add_trace(go.Scatter(x=pnl.index, y=bh.cumsum() * 100, name=T("buy & hold long USD", "держать лонг USD"),
                               line=dict(color="black", dash="dash", width=1.2)))
        f.add_trace(go.Scatter(x=pnl.index, y=pnl.cumsum() * 100, name=model,
                               line=dict(color=COLORS[model], width=2)))
        shade(f)
        st.plotly_chart(f, width="stretch")

        a1, a2, a3 = st.columns(3)
        with a1:
            f = base_fig(320, T("Sharpe vs 1,000 random strategies", "Sharpe против 1 000 случайных стратегий"))
            f.add_trace(go.Histogram(x=rsr, nbinsx=50, marker_color="#bbbbbb", name=T("random", "случайные")))
            f.add_vline(x=s["sharpe"], line_color=COLORS[model], line_width=3,
                        annotation_text=f"{model} {s['sharpe']:.2f}")
            f.update_layout(hovermode="closest", showlegend=False, xaxis_title="Sharpe")
            st.plotly_chart(f, width="stretch")
        with a2:
            costs = np.arange(0, 10.5, 0.5)
            f = base_fig(320, T("Sharpe vs costs and execution delay", "Sharpe от издержек и задержки"))
            for L, dash in [(0, "solid"), (1, "dot")]:
                fw = in_period(pred["fwd_ret"].shift(-L)).reindex(pnl.index)
                srs = [sharpe((pos * fw + pos * car - cc / 1e4 * pos.diff().fillna(pos).abs()).dropna().values) for cc in costs]
                f.add_trace(go.Scatter(x=costs, y=srs, name=T(f"delay {L}d", f"задержка {L} дн."),
                                       line=dict(color=COLORS[model], dash=dash, width=2)))
            f.add_hline(y=0, line_color="black", line_width=0.8)
            f.update_layout(xaxis_title=T("bp per side", "бп за сторону"), yaxis_title="Sharpe", hovermode="closest")
            st.plotly_chart(f, width="stretch")
        with a3:
            dpos = pos.diff().fillna(pos).abs()
            parts = {T("spot", "спот"): (pos * fwd).mean() * TD, T("carry", "керри"): (pos * car).mean() * TD,
                     T("costs", "издержки"): -(cost / 1e4 * dpos).mean() * TD}
            f = base_fig(320, T("Where the P&L comes from, % / yr", "Откуда P&L, % в год"))
            f.add_trace(go.Bar(x=list(parts), y=[v * 100 for v in parts.values()],
                               marker_color=["#1f6fb4", "#2a9d8f", "#d6452f"],
                               text=[f"{v * 100:+.1f}%" for v in parts.values()], textposition="outside"))
            f.update_layout(showlegend=False, hovermode="closest")
            st.plotly_chart(f, width="stretch")
        st.caption(T(
            "The dotted line is the key test: entering one FIX later removes the edge. The 'signal' is a one-day "
            "autocorrelation of the midday FIX series (0.06 vs −0.005 for market closes), not tradable foresight.",
            "Пунктир — ключевой тест: вход на один фиксинг позже убирает эдж. «Сигнал» — это однодневная "
            "автокорреляция полуденного ряда FIX (0,06 против −0,005 у рыночных закрытий), а не торгуемое предвидение."))

    b1, b2 = st.columns([1, 1.4])
    with b1:
        p = in_period(pred[f"p_{model}"])
        f = base_fig(320, T("Model probabilities P(USD up tomorrow)", "Вероятности модели P(USD вырастет завтра)"))
        f.add_trace(go.Histogram(x=p, nbinsx=60, marker_color=COLORS[model]))
        for v in (0.5 - thr, 0.5 + thr):
            f.add_vline(x=v, line_dash="dash", line_color="black")
        f.update_layout(showlegend=False, hovermode="closest", xaxis_title="p")
        st.plotly_chart(f, width="stretch")
        st.caption(T("Probabilities sit close to 0.5: the model itself is barely more confident than a coin.",
                     "Вероятности жмутся к 0,5: модель сама почти не увереннее монетки."))
    with b2:
        from sklearn.metrics import roc_auc_score
        d = in_period(pred)
        rows = []
        for y, g in d.groupby(d.index.year):
            pp = g[f"p_{model}"]
            pnl_y = pnl[pnl.index.year == y]
            rows.append({T("year", "год"): y, "accuracy": ((pp > 0.5) == (g.y == 1)).mean(),
                         "AUC": roc_auc_score(g.y, pp) if pp.nunique() > 1 and g.y.nunique() > 1 else np.nan,
                         T("up-day share", "доля дней роста"): g.y.mean(),
                         T("P&L, %", "P&L, %"): pnl_y.sum() * 100 if active else np.nan})
        st.markdown("**" + T("Classification by year", "Классификация по годам") + "**")
        st.dataframe(pd.DataFrame(rows).set_index(T("year", "год")).style.format("{:.3f}")
                     .background_gradient(subset=["accuracy"], cmap="RdYlGn", vmin=0.45, vmax=0.55),
                     width="stretch", height=37 * (len(rows) + 1) + 3)

# ================================================================= B1 VOLATILITY
with tab_vol:
    st.markdown(T(
        "Each model forecasts tomorrow's variance from data up to today (rolling 1,000-day window, refit every 20 days). "
        "The true variance is never observed, so forecasts are scored against r² (very noisy) with QLIKE.",
        "Каждая модель прогнозирует завтрашнюю дисперсию по данным до сегодня (окно 1 000 дней, переоценка раз в 20 дней). "
        "Настоящая дисперсия не наблюдается, поэтому прогнозы сравниваются с r² (очень шумный прокси) по QLIKE."))
    c = st.columns([2, 1, 1])
    sel = c[0].multiselect(T("Models", "Модели"), VOL_MODELS, default=["GARCH", "LightGBM"])
    annual = c[1].toggle(T("Annualised", "В годовых"), True)
    show_abs = c[2].toggle(T("Show realised vol (20 days)", "Показать реальную вол. (20 дней)"), True,
                           help=T("Trailing 20-day standard deviation of returns: a smoother view of what actually happened",
                                  "Скользящее 20-дневное стандартное отклонение: сглаженная картина того, что было на самом деле"))
    scale = np.sqrt(TD) if annual else 1.0
    f = base_fig(450, T("Forecast volatility vs realised moves", "Прогноз волатильности vs реальные движения"),
                 "%" + ("" if annual else T(" per day", " в день")))
    if show_abs:
        xa = in_period(X.rolling(20).std().reindex(EVAL_IDX)) * scale
        f.add_trace(go.Scatter(x=xa.index, y=xa.values, line=dict(color="rgba(60,60,60,0.55)", width=1),
                               fill="tozeroy", fillcolor="rgba(150,150,150,0.18)", name=T("realised 20d", "реальная 20 дн.")))
    for mdl in sel:
        s2 = in_period(fc.xs(mdl, level="model")["sigma2"])
        f.add_trace(go.Scatter(x=s2.index, y=np.sqrt(s2) * scale, name=mdl, line=dict(color=COLORS.get(mdl), width=1.6)))
    shade(f)
    f.update_layout(bargap=0)
    st.plotly_chart(f, width="stretch")

    # evaluation over the period
    proxy = in_period((X ** 2).reindex(EVAL_IDX))
    proxy = proxy[proxy > 0]
    base_ql = qlike(proxy.values, fc.xs("GARCH", level="model")["sigma2"].reindex(proxy.index).values)
    rows = {}
    for mdl in VOL_MODELS:
        h = fc.xs(mdl, level="model")["sigma2"].reindex(proxy.index).values
        ql = qlike(proxy.values, h)
        b_, a_ = np.polyfit(h, proxy.values, 1)
        r2 = np.corrcoef(h, proxy.values)[0, 1] ** 2
        dm = dm_test(ql, base_ql) if mdl != "GARCH" else {"dm_stat": np.nan, "p_two": np.nan}
        rows[mdl] = {"QLIKE": ql.mean(), "MSE": np.mean((proxy.values - h) ** 2), "MZ b": b_, "MZ R²": r2,
                     T("DM vs GARCH", "DM vs GARCH"): dm["dm_stat"], "DM p": dm["p_two"],
                     T("fcst vol %/yr", "прогноз %/год"): np.sqrt(h).mean() * np.sqrt(TD),
                     T("real vol %/yr", "факт %/год"): np.sqrt(proxy.mean() * TD)}
    ev = pd.DataFrame(rows).T.sort_values("QLIKE")
    ev.insert(0, T("rank", "место"), range(1, len(ev) + 1))
    l, r_ = st.columns([1.6, 1])
    with l:
        st.markdown("**" + T(f"Forecast evaluation, {START.date()} → {END.date()} ({len(proxy)} days)",
                             f"Оценка прогнозов, {START.date()} → {END.date()} ({len(proxy)} дн.)") + "**")
        st.dataframe(ev.style.format({c_: ("{:.0f}" if c_ == T("rank", "место") else "{:.2f}" if "%" in c_ else "{:.3f}")
                                      for c_ in ev.columns}, na_rep="—")
                     .background_gradient(subset=["QLIKE"], cmap="RdYlGn_r"), width="stretch")
        st.caption(T("QLIKE: lower is better. MZ b: 1 = unbiased (b < 1: the forecast overreacts). "
                     "DM > 0 with small p: significantly worse than GARCH.",
                     "QLIKE: чем меньше, тем лучше. MZ b: 1 = без смещения (b < 1: прогноз переигрывает). "
                     "DM > 0 при маленьком p: значимо хуже GARCH."))
    with r_:
        k = np.linspace(0.2, 3, 200)
        f = base_fig(330, T("Why QLIKE: penalty for forecast/true ratio", "Почему QLIKE: штраф за отношение прогноз/факт"))
        f.add_trace(go.Scatter(x=k, y=1 / k - np.log(1 / k) - 1, name="QLIKE", line=dict(color="#d6452f", width=2)))
        f.add_trace(go.Scatter(x=k, y=(1 - k) ** 2, name=T("squared error", "квадрат ошибки"),
                               line=dict(color="#1f6fb4", width=2, dash="dot")))
        f.add_vline(x=1, line_color="black", line_width=0.8)
        f.update_layout(xaxis_title=T("forecast ÷ true variance", "прогноз ÷ истинная дисперсия"), hovermode="closest",
                        yaxis_range=[0, 3])
        st.plotly_chart(f, width="stretch")
        st.caption(T("Left of 1 = risk under-forecast. QLIKE punishes it much harder than over-forecasting, which is "
                     "what a risk manager wants.",
                     "Левее 1 = риск недооценён. QLIKE наказывает это гораздо сильнее, чем переоценку, — "
                     "именно то, что нужно риск-менеджеру."))
    if GPARAMS is not None:
        with st.expander(T("GARCH parameters over the refits", "Параметры GARCH по переоценкам")):
            g = GPARAMS[GPARAMS.model.isin(["GARCH", "GJR-GARCH"])].copy()
            g["persistence α+β"] = g["alpha[1]"] + g["beta[1]"] + 0.5 * g["gamma[1]"].fillna(0)
            fig = make_subplots(rows=1, cols=2, subplot_titles=[T("persistence α+β(+γ/2)", "устойчивость α+β(+γ/2)"),
                                                                 T("Student-t ν (tail thickness)", "ν Стьюдента (толщина хвостов)")])
            for mdl, gg in g.groupby("model"):
                fig.add_trace(go.Scatter(x=gg.date, y=gg["persistence α+β"], name=mdl, line=dict(color=COLORS[mdl])), 1, 1)
                fig.add_trace(go.Scatter(x=gg.date, y=gg.nu, name=mdl, showlegend=False, line=dict(color=COLORS[mdl])), 1, 2)
            fig.update_layout(template="plotly_white", height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch")
            st.caption(T("Persistence near 1: a volatility shock fades slowly (half-life of weeks). ν ≈ 6–9: fat tails.",
                         "Устойчивость около 1: шок волатильности затухает медленно (полураспад — недели). ν ≈ 6–9: толстые хвосты."))

# ================================================================= B2-B3 VaR


@st.cache_data
def hs_var(level: float) -> dict:
    out = historical_var(X, 1 - level, cfg["var"]["hs_window"])
    return {k: v.reindex(EVAL_IDX) for k, v in out.items()}


def var_series(model_name: str, expo: str, level: float) -> pd.DataFrame | None:
    """VaR / ES (% of notional, positive) and loss for one model, exposure and level."""
    x = X.reindex(EVAL_IDX)
    loss = -x if expo == "long USD" else x
    if model_name == "HS-250":
        d = hs_var(level)[expo].copy()
    elif model_name.endswith(" FHS"):
        if abs(level - 0.99) > 1e-9:
            return None
        d = var_store[(var_store.model == model_name) & (var_store.exposure == expo)].set_index("date")[["var", "es"]]
    else:
        f = fc.xs(model_name[:-2], level="model")
        mu, sig, nu = f["mu"], np.sqrt(f["sigma2"]), f["nu"].values
        q, es = -std_t_quantile(1 - level, nu), std_t_es(1 - level, nu)
        sgn = -1 if expo == "long USD" else 1
        d = pd.DataFrame({"var": sgn * mu + sig * q, "es": sgn * mu + sig * es})
    d = d.reindex(EVAL_IDX)
    d["loss"] = loss
    d["breach"] = (d["loss"] > d["var"]).astype(int)
    return d


def tl_zones(level: float, window: int = 250) -> tuple[int, int]:
    q = 1 - level
    cdf = stats.binom.cdf(np.arange(window + 1), window, q)
    return int(np.max(np.where(cdf < 0.95)[0])), int(np.max(np.where(cdf < 0.9999)[0]))


VAR_MODELS = sorted(var_store.model.unique(), key=lambda s: (s == "HS-250", s))

with tab_var:
    st.markdown(T(
        "One-day VaR: the loss exceeded on only (1 − level) of days. ES: the average loss on those days. "
        "**Long USD** loses when the peso strengthens; **long MXN** loses in peso sell-offs (the fat tail).",
        "Однодневный VaR: убыток, который превышается лишь в (1 − уровень) доле дней. ES: средний убыток в такие дни. "
        "**Лонг USD** теряет, когда песо крепнет; **лонг MXN** — при обвалах песо (толстый хвост)."))
    c = st.columns([1.3, 1, 1.4])
    vm = c[0].selectbox(T("VaR model", "Модель VaR"), VAR_MODELS, index=VAR_MODELS.index(CHOSEN),
                        help=T("'t' = parametric Student-t; 'FHS' = filtered historical simulation; HS-250 = last 250 days",
                               "«t» = параметрический Стьюдент; «FHS» = фильтрованная историческая симуляция; HS-250 = последние 250 дней"))
    expo = c[1].radio(T("Exposure", "Позиция"), ["long MXN", "long USD"], horizontal=True)
    level = c[2].select_slider(T("Confidence level", "Уровень доверия"), [0.95, 0.975, 0.99, 0.995], value=0.99,
                               format_func=lambda v: f"{v:.1%}")
    d_all = var_series(vm, expo, level)
    if d_all is None:
        st.warning(T("FHS quantiles were stored at 99% only; showing 99%.", "Квантили FHS сохранены только для 99%; показываю 99%."))
        level = 0.99
        d_all = var_series(vm, expo, level)
    d = in_period(d_all).dropna()
    p = 1 - level
    b = d["breach"].values
    lr, pk = kupiec_pof(b, p)
    ch = christoffersen(b, p)
    br = d[d.breach == 1]
    m = st.columns(6)
    m[0].metric(T("Breaches", "Пробои"), f"{int(b.sum())}", T(f"expected {len(b) * p:.1f}", f"ожидается {len(b) * p:.1f}"),
                delta_color="off", delta_arrow="off")
    m[1].metric("Kupiec p", pval_badge(pk), help=T("Is the NUMBER of breaches consistent with the level?",
                                                   "Совместимо ли КОЛИЧЕСТВО пробоев с уровнем?"))
    m[2].metric("Christoffersen p", pval_badge(ch["p_ind"]), help=T("Do breaches cluster in time?", "Идут ли пробои кучками?"))
    m[3].metric(T("Cond. coverage p", "Cond. coverage p"), pval_badge(ch["p_cc"]))
    m[4].metric(T("Avg VaR / ES, %", "Ср. VaR / ES, %"), f"{d['var'].mean():.2f} / {d['es'].mean():.2f}")
    m[5].metric(T("ES ratio", "ES ratio"), num(br["loss"].mean() / br["es"].mean()) if len(br) else "—",
                help=T("Average breach loss ÷ forecast ES. ≈1 = ES is honest", "Средний убыток при пробое ÷ прогноз ES. ≈1 = ES честный"))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05)
    pnl_ = -d["loss"]
    fig.add_trace(go.Scatter(x=d.index, y=pnl_, mode="markers", marker=dict(color="rgba(110,110,110,0.45)", size=3),
                             name=T("daily P&L, %", "дневной P&L, %")), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=-d["var"], line=dict(color="#d6452f", width=1.3), name=f"−VaR {level:.1%}"), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=-d["es"], line=dict(color="#7a1f12", width=1, dash="dot"), name="−ES"), 1, 1)
    fig.add_trace(go.Scatter(x=br.index, y=-br["loss"], mode="markers", marker=dict(color="#d6452f", size=8, line=dict(color="#7a1f12", width=1)),
                             name=T(f"breach ({len(br)})", f"пробой ({len(br)})")), 1, 1)
    W = cfg["var"]["traffic_light_window"]
    gmax, ymax = tl_zones(level, W)
    cnt = d_all["breach"].rolling(W).sum().reindex(d.index)
    top = max(float(cnt.max() if cnt.notna().any() else 0), ymax + 2)
    for y0, y1, col in [(-0.5, gmax + 0.5, "rgba(42,157,143,0.18)"), (gmax + 0.5, ymax + 0.5, "rgba(233,196,106,0.30)"),
                        (ymax + 0.5, top + 1, "rgba(214,69,47,0.20)")]:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=col, line_width=0, row=2, col=1)
    fig.add_trace(go.Scatter(x=cnt.index, y=cnt, line=dict(color="black", width=1.3),
                             name=T("breaches in last 250 days", "пробои за 250 дней")), 2, 1)
    shade(fig, row=1, col=1)
    fig.update_layout(template="plotly_white", height=560, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      bargap=0, legend=dict(orientation="h", y=1.04, x=0))
    fig.update_yaxes(title_text="%", row=1, col=1)
    fig.update_yaxes(title_text=T("Basel light", "Светофор"), row=2, col=1)
    st.plotly_chart(fig, width="stretch")
    zc = cnt.dropna()
    if len(zc):
        st.caption(T(f"Traffic light over rolling {W}-day windows: green ≤ {gmax}, yellow ≤ {ymax}, red above "
                     f"(binomial 95% / 99.99% cut-offs; Basel's 4/9 at 99%). In this period: "
                     f"{(zc <= gmax).mean():.0%} green · {((zc > gmax) & (zc <= ymax)).mean():.0%} yellow · {(zc > ymax).mean():.0%} red.",
                     f"Светофор по скользящим окнам {W} дней: зелёный ≤ {gmax}, жёлтый ≤ {ymax}, выше — красный "
                     f"(биномиальные пороги 95% / 99,99%; при 99% это базельские 4/9). В этом периоде: "
                     f"{(zc <= gmax).mean():.0%} зелёный · {((zc > gmax) & (zc <= ymax)).mean():.0%} жёлтый · {(zc > ymax).mean():.0%} красный."))

    st.markdown("**" + T(f"All models at {level:.1%}, {expo}, this period", f"Все модели при {level:.1%}, {expo}, этот период") + "**")
    rows = {}
    for mm in VAR_MODELS:
        dd = var_series(mm, expo, level)
        if dd is None:
            continue
        dd_all = dd
        dd = in_period(dd).dropna()
        bb = dd["breach"].values
        _, pk_ = kupiec_pof(bb, p)
        ch_ = christoffersen(bb, p)
        c250 = dd_all["breach"].rolling(W).sum().reindex(dd.index).dropna()
        red = float((c250 > ymax).mean()) if len(c250) else np.nan
        rows[mm] = {T("breaches", "пробои"): int(bb.sum()), T("expected", "ожидается"): len(bb) * p,
                    "Kupiec p": pk_, "CC p": ch_["p_cc"], T("red windows", "красные окна"): red,
                    T("avg VaR %", "средний VaR %"): dd["var"].mean(), T("avg ES %", "средний ES %"): dd["es"].mean(),
                    T("passes", "проходит"): "✅" if (pk_ > 0.05 and ch_["p_cc"] > 0.05 and not red > 0) else "❌"}
    tb = pd.DataFrame(rows).T
    st.dataframe(tb.style.format({c: "{:.3f}" for c in tb.columns if c not in (T("breaches", "пробои"), T("passes", "проходит"))})
                 .apply(lambda r: ["background-color: rgba(31,111,180,0.12)" if r.name == vm else "" for _ in r], axis=1),
                 width="stretch", height=35 * (len(tb) + 1) + 3)
    st.caption(T(f"The project's selection rule (full 2015+, 99%) picked {CHOSEN}: pass Kupiec + CC on long MXN with no red "
                 "window, prefer models that also pass long USD, then take the lowest average VaR.",
                 f"Правило выбора проекта (весь 2015+, 99%) выбрало {CHOSEN}: пройти Kupiec + CC для лонга MXN без красных "
                 "окон, предпочесть модели, проходящие и лонг USD, затем взять наименьший средний VaR."))

# ================================================================= B4 VOL TARGETING
with tab_vt:
    st.markdown(T(
        "A peso carry trade: long MXN against USD, earning the rate differential. Fixed size = 1× every day. "
        "Vol-targeted size = min(target ÷ forecast volatility, cap): smaller when risk is high, bigger when calm.",
        "Керри-трейд на песо: лонг MXN против USD, зарабатываем разницу ставок. Фиксированный размер = 1× каждый день. "
        "Таргетинг: размер = min(цель ÷ прогноз волатильности, потолок): меньше в шторм, больше в штиль."))
    c = st.columns(4)
    best = TABLES["b1_vol_eval_r2"].iloc[0, 0] if "b1_vol_eval_r2" in TABLES else "GARCH"
    vmod = c[0].selectbox(T("Sizing model", "Модель для размера"), VOL_MODELS, index=VOL_MODELS.index(best))
    tgt = c[1].slider(T("Target vol, % / yr", "Целевая волатильность, %/год"), 2.0, 25.0,
                      cfg["vol_target"]["target_vol_annual"] * 100, 0.5)
    cap = c[2].slider(T("Leverage cap, ×", "Потолок плеча, ×"), 0.5, 4.0, float(cfg["vol_target"]["max_leverage"]), 0.25)
    vcost = c[3].slider(T("Costs, bp per side", "Издержки, бп за сторону"), 0.0, 10.0,
                        float(cfg["backtest"]["cost_bps_per_side"]), 0.5, key="vtcost")

    sig_next = (np.sqrt(fc.xs(vmod, level="model")["sigma2"]) / 100).reindex(fx.index).shift(-1)
    dv = pd.DataFrame({"fwd": fx["ret"].shift(-1), "carry": -fx["carry"], "sig": sig_next}).dropna()
    dv = in_period(dv[dv.index >= cfg["periods"]["eval_start"]])
    dv["pos_fixed"] = 1.0
    dv["pos_target"] = np.minimum(tgt / 100 / np.sqrt(TD) / dv["sig"], cap)
    res = {}
    for k_ in ["fixed", "target"]:
        ps = dv[f"pos_{k_}"]
        dv[f"pnl_{k_}"] = -ps * dv["fwd"] + ps * dv["carry"] - vcost / 1e4 * ps.diff().fillna(ps).abs()
        st_ = perf_stats(dv[f"pnl_{k_}"], trading_days=TD)
        mo = dv[f"pnl_{k_}"].groupby(dv.index.to_period("M")).sum()
        st_.update({"worst month": mo.min(), "worst day": dv[f"pnl_{k_}"].min(), "avg leverage": ps.mean(),
                    "Calmar": st_["ann_return"] / abs(st_["max_drawdown"]) if st_["max_drawdown"] < 0 else np.nan})
        for name, (a, b_) in STRESS.items():
            if a >= dv.index.min() and b_ <= dv.index.max():
                st_[f"P&L {name}"] = dv[f"pnl_{k_}"].loc[a:b_].sum()
        res[k_] = st_
    m = st.columns(4)
    for i, (key, lab) in enumerate([("sharpe", "Sharpe"), ("max_drawdown", T("Max drawdown", "Макс. просадка")),
                                    ("worst month", T("Worst month", "Худший месяц")), ("ann_vol", T("Vol / yr", "Волатильность / год"))]):
        a_, b_ = res["fixed"][key], res["target"][key]
        m[i].metric(lab + T(" (targeted)", " (таргет)"), num(b_) if key == "sharpe" else pct(b_),
                    (f"{b_ - a_:+.2f}" if key == "sharpe" else f"{(b_ - a_) * 100:+.1f} pp") + T(" vs fixed", " vs фикс."),
                    delta_color="inverse" if key == "ann_vol" else "normal")

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.5, 0.25, 0.25], vertical_spacing=0.04,
                        subplot_titles=[T("cumulative P&L, % of capital", "накопленный P&L, % капитала"),
                                        T("position size, × notional", "размер позиции, × номинала"),
                                        T("realised strategy vol, rolling 63 days, %/yr", "реальная волатильность стратегии, 63 дня, %/год")])
    for k_, col, lab in [("fixed", "#8c8c8c", T("fixed 1×", "фикс. 1×")), ("target", "#d6452f", T(f"targeted {tgt:.1f}%", f"таргет {tgt:.1f}%"))]:
        fig.add_trace(go.Scatter(x=dv.index, y=dv[f"pnl_{k_}"].cumsum() * 100, name=lab, line=dict(color=col, width=1.6)), 1, 1)
        fig.add_trace(go.Scatter(x=dv.index, y=dv[f"pos_{k_}"], showlegend=False, line=dict(color=col, width=1)), 2, 1)
        rv = dv[f"pnl_{k_}"].rolling(63).std() * np.sqrt(TD) * 100
        fig.add_trace(go.Scatter(x=dv.index, y=rv, showlegend=False, line=dict(color=col, width=1)), 3, 1)
    fig.add_hline(y=tgt, line_dash="dash", line_color="#d6452f", row=3, col=1)
    shade(fig, row=1, col=1)
    fig.update_layout(template="plotly_white", height=680, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.06, x=0))
    st.plotly_chart(fig, width="stretch")
    tbl = pd.DataFrame(res).rename(columns={"fixed": T("fixed 1×", "фикс. 1×"), "target": T("vol-targeted", "таргет")})
    names = {"ann_return": T("return / yr", "доходность / год"), "ann_vol": T("volatility / yr", "волатильность / год"),
             "sharpe": "Sharpe", "max_drawdown": T("max drawdown", "макс. просадка"), "worst month": T("worst month", "худший месяц"),
             "worst day": T("worst day", "худший день"), "avg leverage": T("average size, ×", "средний размер, ×"), "Calmar": "Calmar"}
    fmt = {k: (lambda v: f"{v:.2f}") if k in ("sharpe", "avg leverage", "Calmar") else (lambda v: f"{v * 100:.1f}%") for k in tbl.index}
    tbl = pd.DataFrame({c_: [fmt[k](tbl.loc[k, c_]) for k in tbl.index] for c_ in tbl.columns},
                       index=[names.get(k, k) for k in tbl.index])
    st.dataframe(tbl, width="stretch", height=37 * (len(tbl) + 1) + 3)
    st.caption(T("Bottom panel: targeting keeps the strategy's realised volatility near the dashed target line; "
                 "fixed size lets it jump in every crisis. Targeting does not create return; it reshapes risk.",
                 "Нижняя панель: таргетинг держит реальную волатильность стратегии около пунктирной цели; "
                 "фиксированный размер даёт ей прыгать в каждом кризисе. Таргетинг не создаёт доходность — он перераспределяет риск."))

# ================================================================= B5 LIMITS
with tab_lim:
    st.markdown(T(
        "Rule: the daily VaR of the peso position must stay below a share of capital (the VaR budget). "
        "**Static limit** = budget ÷ a stressed VaR (a high quantile of the model's VaR history). "
        "**Dynamic limit** = budget ÷ today's VaR.",
        "Правило: дневной VaR позиции в песо должен оставаться ниже доли капитала (VaR-бюджет). "
        "**Статический лимит** = бюджет ÷ стрессовый VaR (высокий квантиль истории VaR модели). "
        "**Динамический лимит** = бюджет ÷ сегодняшний VaR."))
    lc = cfg["limits"]
    c = st.columns(5)
    lm = c[0].selectbox(T("VaR model", "Модель VaR"), VAR_MODELS,
                        index=VAR_MODELS.index(CHOSEN), key="limmodel")
    lexpo = c[1].radio(T("Exposure", "Позиция"), ["long MXN", "long USD"], horizontal=True, key="limexpo")
    capital = c[2].number_input(T("Capital, USD M", "Капитал, млн USD"), 5.0, 500.0, lc["capital_usd"] / 1e6, 5.0)
    share = c[3].slider(T("VaR budget, % of capital", "VaR-бюджет, % капитала"), 0.1, 2.0, lc["var_share_of_capital"] * 100, 0.05)
    sq = c[4].slider(T("Stress quantile of VaR", "Стрессовый квантиль VaR"), 0.50, 1.00, lc["stressed_var_quantile"], 0.01)
    dl = in_period(var_series(lm, lexpo, 0.99)).dropna()
    budget = capital * 1e6 * share / 100
    stressed = dl["var"].quantile(sq) / 100
    static = np.floor(budget / stressed / 1e6 * 2) / 2 * 1e6
    dyn = budget / (dl["var"] / 100)
    var_static = dl["var"] / 100 * static
    loss_static = dl["loss"] / 100 * static
    m = st.columns(5)
    m[0].metric(T("VaR budget", "VaR-бюджет"), f"${budget / 1e3:,.0f}k")
    m[1].metric(T("Static limit", "Статический лимит"), f"${static / 1e6:,.1f}M",
                help=T("Rounded down to 0.5M", "Округлено вниз до 0,5 млн"))
    m[2].metric(T("Dynamic limit, last day", "Динамический лимит, последний день"), f"${dyn.iloc[-1] / 1e6:,.1f}M",
                T(f"min ${dyn.min() / 1e6:,.1f}M on {dyn.idxmin().date()}", f"мин. ${dyn.min() / 1e6:,.1f}M, {dyn.idxmin().date()}"),
                delta_color="off", delta_arrow="off")
    m[3].metric(T("Days VaR at static limit > budget", "Дней, когда VaR на лимите > бюджета"), pct((var_static > budget).mean(), 1))
    m[4].metric(T("Worst day at static limit", "Худший день на лимите"), f"${loss_static.max() / 1e3:,.0f}k",
                T(f"{int((loss_static > budget).sum())} days above budget", f"{int((loss_static > budget).sum())} дн. выше бюджета"),
                delta_color="off", delta_arrow="off")
    f = base_fig(420, T("Position limit, USD millions", "Лимит позиции, млн USD"))
    f.add_trace(go.Scatter(x=dyn.index, y=dyn / 1e6, name=T("dynamic limit", "динамический лимит"),
                           line=dict(color="#1f6fb4", width=1.3), fill="tozeroy", fillcolor="rgba(31,111,180,0.08)"))
    f.add_hline(y=static / 1e6, line_color="#d6452f", line_width=2,
                annotation_text=T(f"static {static / 1e6:.1f}M", f"статический {static / 1e6:.1f}M"),
                annotation_position="bottom left")
    f.add_hline(y=lc["exposure_usd"] / 1e6, line_color="black", line_dash="dot",
                annotation_text=T("illustrative 10M position", "иллюстративная позиция 10M"), annotation_position="top right")
    shade(f)
    st.plotly_chart(f, width="stretch")
    f = base_fig(320, T("Position held at the static limit: daily loss vs VaR budget, USD k",
                        "Позиция на статическом лимите: дневной убыток vs VaR-бюджет, тыс. USD"))
    f.add_trace(go.Bar(x=loss_static.index, y=loss_static / 1e3, marker_color="rgba(150,150,150,0.6)", name=T("loss", "убыток")))
    f.add_trace(go.Scatter(x=var_static.index, y=var_static / 1e3, line=dict(color="#d6452f", width=1.2), name="VaR"))
    f.add_hline(y=budget / 1e3, line_dash="dash", line_color="black", annotation_text=T("budget", "бюджет"))
    f.update_layout(bargap=0)
    st.plotly_chart(f, width="stretch")

# ================================================================= LEARN
with tab_learn:
    st.markdown("### " + T("Two calculators", "Два калькулятора"))
    l, r_ = st.columns(2)
    with l:
        st.markdown("**" + T("Kupiec POF test", "Тест Kupiec (POF)") + "**")
        kc = st.columns(3)
        Tn = kc[0].number_input(T("Days T", "Дней T"), 50, 10000, 3005, 50)
        xb = kc[1].number_input(T("Breaches x", "Пробоев x"), 0, 1000, 39, 1)
        lv = kc[2].selectbox(T("Level", "Уровень"), [0.95, 0.975, 0.99, 0.995], index=2, format_func=lambda v: f"{v:.1%}")
        xb = min(int(xb), int(Tn))
        lr_, pk_ = kupiec_pof(np.r_[np.ones(xb), np.zeros(Tn - xb)], 1 - lv)
        xs_ = np.arange(Tn + 1)
        q_ = 1 - lv
        pi_ = xs_ / Tn
        lr_all = -2 * (xlogy(Tn - xs_, 1 - q_) + xlogy(xs_, q_)) + 2 * (xlogy(Tn - xs_, 1 - pi_) + xlogy(xs_, pi_))
        ok = xs_[stats.chi2.sf(lr_all, 1) > 0.05]
        st.metric("LR / p-value", f"{lr_:.2f} / {pk_:.3f}", T("passes" if pk_ > 0.05 else "rejected", "проходит" if pk_ > 0.05 else "отклонён"),
                  delta_color="normal" if pk_ > 0.05 else "inverse")
        if len(ok):
            st.caption(T(f"Expected {Tn * (1 - lv):.1f}. Accepted range at 5%: {ok[0]}–{ok[-1]} breaches.",
                         f"Ожидается {Tn * (1 - lv):.1f}. Допустимый диапазон при 5%: {ok[0]}–{ok[-1]} пробоев."))
        st.latex(r"LR = -2\ln\frac{(1-p)^{T-x}p^{x}}{(1-\hat\pi)^{T-x}\hat\pi^{x}},\quad \hat\pi=\frac{x}{T},\quad LR\sim\chi^2_1")
    with r_:
        st.markdown("**" + T("Multiple testing", "Множественные проверки") + "**")
        kk = st.slider(T("Number of strategies tried", "Сколько стратегий перепробовано"), 1, 100, 9)
        al = st.select_slider("α", [0.01, 0.05, 0.10], value=0.05)
        st.metric(T("Chance at least one looks significant by luck", "Шанс, что хоть одна «значима» случайно"),
                  pct(1 - (1 - al) ** kk, 0))
        st.metric(T("Bonferroni threshold per test", "Порог Бонферрони на одну проверку"), f"{al / kk:.4f}")
        xs = np.arange(1, 101)
        f = base_fig(220)
        f.add_trace(go.Scatter(x=xs, y=(1 - (1 - al) ** xs) * 100, line=dict(color="#d6452f")))
        f.add_vline(x=kk, line_dash="dot")
        f.update_layout(showlegend=False, xaxis_title=T("tries", "попыток"), yaxis_title="%", hovermode="closest")
        st.plotly_chart(f, width="stretch")

    st.markdown("### " + T("Glossary", "Словарь метрик"))
    G = [
        ("p-value", "The probability of a result at least this strong if there were no real effect. Small (< 0.05): hard to blame luck.",
         "Вероятность получить такой же или более сильный результат, если эффекта нет. Маленькое (< 0,05) — на случайность списать трудно."),
        ("Accuracy / AUC", "Share of days the direction is right (0.5 = coin). AUC: chance an up-day gets a higher p than a down-day (0.5 = coin).",
         "Доля дней с угаданным направлением (0,5 = монетка). AUC: шанс, что дню роста модель даст p выше, чем дню падения (0,5 = монетка)."),
        ("Log loss / Brier", "Penalties for wrong probabilities; log loss punishes confident mistakes hardest. Always saying 50/50 gives 0.693 / 0.25.",
         "Штрафы за неверные вероятности; log loss сильнее всего бьёт за уверенные ошибки. Всегда «50/50» даёт 0,693 / 0,25."),
        ("Sharpe", "Annual return ÷ annual volatility: pay per unit of risk. 0.5 decent, 1 good.",
         "Годовая доходность ÷ годовая волатильность: плата за единицу риска. 0,5 — неплохо, 1 — хорошо."),
        (T("Max drawdown", "Макс. просадка"), "Deepest peak-to-trough fall of cumulative P&L.", "Самое глубокое падение накопленного P&L от пика до дна."),
        (T("Turnover", "Оборот"), "How many times a year the position is fully traded; drives costs.", "Сколько раз в год позиция полностью переворачивается; от него зависят издержки."),
        ("Diebold–Mariano", "Compares two forecasts' daily losses, allowing for autocorrelation. Small p: one is really better.",
         "Сравнивает дневные потери двух прогнозов с учётом автокорреляции. Маленький p: один реально лучше."),
        (T("Block bootstrap", "Блочный бутстрап"), "Rebuild history from ~20-day blocks thousands of times to get a range for the Sharpe ratio.",
         "Тысячи раз пересобираем историю из блоков ~20 дней и получаем интервал для Sharpe."),
        ("QLIKE", "Volatility forecast loss: ratio − ln(ratio) − 1. Ranks models correctly even with a noisy proxy; punishes under-forecasting.",
         "Функция потерь прогноза волатильности: отношение − ln(отношение) − 1. Правильно ранжирует даже с шумным прокси; сильнее наказывает недооценку."),
        ("Mincer–Zarnowitz", "Regress realised on forecast: a perfect forecast has a = 0, b = 1. b < 1: the forecast overreacts.",
         "Регрессия факта на прогноз: у идеального a = 0, b = 1. b < 1 — прогноз переигрывает."),
        ("VaR", "Loss threshold exceeded on only 1% of days (at 99%). Tells where the tail starts.",
         "Порог убытка, превышаемый лишь в 1% дней (при 99%). Говорит, где начинается хвост."),
        ("Expected Shortfall", "Average loss on the days beyond VaR. Tells how bad the tail is.",
         "Средний убыток в дни за пределами VaR. Говорит, насколько плох хвост."),
        ("Kupiec", "Is the number of breaches consistent with the VaR level?", "Совместимо ли число пробоев с уровнем VaR?"),
        ("Christoffersen", "Do breaches come in clusters? Clusters mean the model reacts too slowly in a crisis.",
         "Идут ли пробои кучками? Кучки значат, что модель слишком медленно реагирует на кризис."),
        (T("Basel traffic light", "Светофор Базеля"), "Breaches in each 250-day window at 99%: 0–4 green, 5–9 yellow (capital add-on), 10+ red (model rejected).",
         "Пробои в окне 250 дней при 99%: 0–4 зелёный, 5–9 жёлтый (надбавка к капиталу), 10+ красный (модель отклоняется)."),
    ]
    for name, en, ru in G:
        with st.expander(name):
            st.markdown(T(en, ru))

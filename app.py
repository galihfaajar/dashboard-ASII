import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter, lfiltic
from scipy.special import gammaln
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Dashboard Saham ASII", layout="wide")
# Folder data di komputer. Jika tidak ada (misalnya di Streamlit Cloud), pakai folder data/ di repo
FOLDER = Path(r"D:\CAMPUS\SEMESTER 5\Analisis Deret Waktu\UAS\asii-dashboard\data")
if not FOLDER.exists():
    FOLDER = Path(__file__).parent / "data"
DATA = FOLDER / "Data_Historis_ASII_Harian.xlsx"
MODELS = {"GARCH(1,1)": ("s", 1, 1), "EGARCH(1,1)": ("e", 1, 1),
          "GJR-GARCH(1,1)": ("gjr", 1, 1)}
CANDIDATES = {**MODELS, "GARCH(1,2)": ("s", 1, 2), "GARCH(2,1)": ("s", 2, 1)}


# ---------- ARMA(0,5)-GARCH Student-t, estimasi serentak seperti rugarch ----------
def filt(x, r, kind, p, q):
    """Residual dan varians bersyarat. x = [ma1..ma5, omega, alpha, (gamma), beta, shape]."""
    e = lfilter([1], np.r_[1, x[:5]], r)
    w, nu = x[5], x[-1]
    v0 = np.mean(e**2)
    if kind == "e":
        a, g, b = x[6:9]
        k = 2 * np.sqrt(nu - 2) * np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / (np.sqrt(np.pi) * (nu - 1))
        h = np.empty(len(r))
        h[0] = v0
        lh = np.log(v0)
        for t, et in enumerate(e[:-1].tolist()):
            z = et / np.exp(lh / 2)
            lh = min(max(w + a * z + g * (abs(z) - k) + b * lh, -20), 20)
            h[t + 1] = np.exp(lh)
        return e, h
    e2 = e**2
    drive = np.full(len(r), w)
    for i in range(p):
        drive += x[6 + i] * np.r_[[v0] * (i + 1), e2[:-(i + 1)]]
    if kind == "gjr":
        neg = e2 * (e < 0)
        drive += x[7] * np.r_[v0 / 2, neg[:-1]]
    den = np.r_[1, -x[-1 - q:-1]]
    h = lfilter([1], den, drive, zi=lfiltic([1], den, [v0] * q))[0]
    return e, h


def nll(x, r, kind, p, q):
    e, h = filt(x, r, kind, p, q)
    if np.any(h <= 0):
        return 1e10
    nu = x[-1]
    ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
          - 0.5 * np.log(h) - (nu + 1) / 2 * np.log1p(e**2 / (h * (nu - 2))))
    return -ll.sum() if np.isfinite(ll).all() else 1e10


def fit(r, kind, p, q, start=None):
    ma = [(-0.99, 0.99)] * 5
    if kind == "e":
        x0 = [0] * 5 + [0.02, -0.03, 0.1, 0.98, 6]
        bounds = ma + [(-1, 1), (-0.5, 0.5), (0, 0.6), (0.5, 0.9999), (2.1, 40)]
        cons = []
    else:
        extra = [0.02] if kind == "gjr" else []
        x0 = [0] * 5 + [0.1] + [0.05 / p] * p + extra + [0.9 / q] * q + [6]
        bounds = ma + [(1e-6, 2)] + [(0, 0.5)] * p + ([(-0.2, 0.5)] if extra else []) + [(0, 0.999)] * q + [(2.1, 40)]
        weight = np.r_[np.zeros(6), np.ones(p), [0.5] * len(extra), np.ones(q), 0]
        cons = [{"type": "ineq", "fun": lambda x: 0.999 - weight @ x}]
    res = minimize(nll, x0 if start is None else start, args=(r, kind, p, q), method="SLSQP",
                   bounds=bounds, constraints=cons, options={"maxiter": 300, "ftol": 1e-9})
    return res.x


# ---------- Data dan perhitungan ----------
@st.cache_data
def load():
    d = pd.read_excel(DATA)
    d["Tanggal"] = pd.to_datetime(d["Tanggal"])
    d = d.dropna(subset=["Tanggal", "Terakhir"]).query("Terakhir > 0")
    return d.sort_values("Tanggal").drop_duplicates("Tanggal").reset_index(drop=True)


@st.cache_data(show_spinner="Mengestimasi kandidat model...")
def candidates(r):
    rows, params = {}, {}
    for name, m in CANDIDATES.items():
        x = fit(r, *m)
        ll = -nll(x, r, *m)
        rows[name] = {"AIC": (2 * len(x) - 2 * ll) / len(r),
                      "BIC": (np.log(len(r)) * len(x) - 2 * ll) / len(r), "LogLik": ll}
        params[name] = x
    return pd.DataFrame(rows).T.sort_values("AIC"), params


@st.cache_data(persist="disk", show_spinner="Menghitung rolling forecast harian (lama saat pertama kali)...")
def rolling(price, n_train):
    r = 100 * np.diff(np.log(price))
    mu, sig = ({k: [] for k in MODELS} for _ in range(2))
    last, arima = {}, []
    # Sama seperti R: model diestimasi ulang setiap hari (refit.every = 1, window recursive)
    for t in range(n_train, len(price)):
        # ARIMA(2,1,2) meniru forecast::Arima di R: ARMA(2,2) pada selisih harga, nilai awal nol
        a = SARIMAX(np.diff(price[:t]), order=(2, 0, 2), concentrate_scale=True,
                    enforce_invertibility=False).fit(start_params=np.zeros(4), method="lbfgs",
                                                     maxiter=100, disp=False)
        arima.append(price[t - 1] + a.forecast(1)[0])
        for k, m in MODELS.items():
            last[k] = fit(r[:t - 1], *m, start=last.get(k))
            e, h = filt(last[k], r[:t], *m)
            mu[k].append(r[t - 1] - e[-1])
            sig[k].append(np.sqrt(h[-1]))
    return ({k: np.array(v) for k, v in mu.items()},
            {k: np.array(v) for k, v in sig.items()}, np.array(arima))


@st.cache_data(show_spinner="Menghitung forecast...")
def future(r, h):
    x = fit(r, "s", 1, 1)
    e, var = filt(x, np.r_[r, 0], "s", 1, 1)
    ma, e = x[:5], e[:-1]
    mean = np.array([sum(ma[j] * e[len(e) + k - j - 1] for j in range(k, 5)) for k in range(h)])
    v = [var[-1]]
    for _ in range(h - 1):
        v.append(x[5] + (x[6] + x[7]) * v[-1])
    return mean, np.sqrt(v), x[-1]


# ---------- Komponen tampilan ----------
def lines(x, series, title, ytitle=""):
    fig = go.Figure([go.Scatter(x=x, y=y, name=k) for k, y in series.items()])
    fig.update_layout(title=title, yaxis_title=ytitle, hovermode="x unified")
    st.plotly_chart(fig)


def corr_plot(col, x, func, title):
    fig = go.Figure(go.Bar(x=np.arange(1, 31), y=func(x, nlags=30)[1:]))
    for s in (1, -1):
        fig.add_hline(y=s * 1.96 / np.sqrt(len(x)), line_dash="dash")
    fig.update_layout(title=title)
    col.plotly_chart(fig)


def qq_plot(col, x, title):
    (tq, sq), (m, c, _) = stats.probplot(x)
    fig = go.Figure([go.Scatter(x=tq, y=sq, mode="markers", name="Data"),
                     go.Scatter(x=tq, y=m * tq + c, name="Garis normal")])
    fig.update_layout(title=title)
    col.plotly_chart(fig)


def dm_test(e1, e2):
    d = e1**2 - e2**2
    n = len(d)
    s = d.mean() / np.sqrt(d.var() / n) * np.sqrt((n - 1) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)


def ratio_slider(key):
    st.session_state.setdefault("ratio", 0.8)
    st.session_state[key] = st.session_state["ratio"]
    return st.slider("Porsi data training", 0.6, 0.9, step=0.05, key=key,
                     on_change=lambda: st.session_state.update(ratio=st.session_state[key]))


# ---------- Halaman ----------
st.title("Dashboard Analisis Saham ASII")
df = load()
date, price = df["Tanggal"], df["Terakhir"].to_numpy(float)
r = 100 * np.diff(np.log(price))
rdate = date[1:]

c = st.columns(4)
c[0].metric("Harga terakhir", f"{price[-1]:,.0f}", f"{r[-1]:.2f}%")
c[1].metric("Tertinggi (penutupan)", f"{price.max():,.0f}")
c[2].metric("Terendah (penutupan)", f"{price.min():,.0f}")
c[3].metric("Jumlah observasi", f"{len(df):,}")

st.markdown("""<style>
[role="tab"] {padding-left: 12px; padding-right: 12px;}
[role="tab"][aria-selected="true"] {background: #e2621b;}
[role="tab"][aria-selected="true"] p {color: white;}
</style>""", unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs(["Eksplorasi", "Return & Diagnostik", "Evaluasi Model", "Forecast"])

with tab1:
    fig = go.Figure(go.Candlestick(x=date, open=df.Pembukaan, high=df.Tertinggi,
                                   low=df.Terendah, close=price, name="ASII"))
    for w in (20, 50, 200):
        fig.add_scatter(x=date, y=df.Terakhir.rolling(w).mean(), name=f"MA{w}",
                        line_color={20: "#3b82f6", 50: "#f59e0b", 200: "#a855f7"}[w])
    fig.update_layout(title="Candlestick dan Moving Average", height=600,
                      xaxis_rangeslider_visible=False)
    st.plotly_chart(fig)
    lines(rdate, {"Log return": r}, "Log Return Harian", "%")
    a, b = st.columns(2)
    fig = go.Figure(go.Histogram(x=r, nbinsx=60, histnorm="probability density", name="Return"))
    xs = np.linspace(r.min(), r.max(), 200)
    fig.add_scatter(x=xs, y=stats.norm.pdf(xs, r.mean(), r.std(ddof=1)), name="Normal")
    fig.update_layout(title="Distribusi Return")
    a.plotly_chart(fig)
    qq_plot(b, r, "QQ-Plot Log Return")
    st.dataframe(pd.DataFrame([{"Mean": r.mean(), "SD": r.std(ddof=1), "Min": r.min(), "Maks": r.max(),
                                "Skewness": stats.skew(r),
                                "Kurtosis": stats.kurtosis(r, fisher=False)}]), hide_index=True)

with tab2:
    n_train = int(len(price) * ratio_slider("ratio_return"))
    train = r[:n_train - 1]
    st.subheader("Uji pada return training")
    uji = pd.DataFrame({
        "Uji": ["ADF", "KPSS", "ARCH-LM residual MA(5)"],
        # Lag dan komponen tren disamakan dengan tseries::adf.test dan kpss.test di R
        "p-value": [adfuller(train, maxlag=int((len(train) - 1) ** (1 / 3)), regression="ct", autolag=None)[1],
                    kpss(train, nlags=int(4 * (len(train) / 100) ** 0.25))[1],
                    het_arch(ARIMA(train, order=(0, 0, 5), trend="n").fit().resid, nlags=12)[1]],
    })
    uji["p-value"] = uji["p-value"].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.4f}")
    st.dataframe(uji, hide_index=True)
    a, b = st.columns(2)
    corr_plot(a, train, acf, "ACF Return Training")
    corr_plot(b, train, pacf, "PACF Return Training")
    st.subheader("Kandidat ARMA(0,5)-GARCH")
    ic, params = candidates(train)
    st.dataframe(ic.round(4))
    name = st.selectbox("Diagnostik model", list(ic.index), index=list(ic.index).index("GARCH(1,1)"))
    e, h = filt(params[name], train, *CANDIDATES[name])
    z = e / np.sqrt(h)
    st.dataframe(pd.DataFrame({
        "Uji": ["Ljung-Box residual (lag 20)", "Ljung-Box residual kuadrat (lag 20)", "ARCH-LM (lag 12)"],
        "p-value": [acorr_ljungbox(z, lags=[20]).lb_pvalue.iloc[0],
                    acorr_ljungbox(z**2, lags=[20]).lb_pvalue.iloc[0], het_arch(z, nlags=12)[1]],
    }), hide_index=True)
    a, b, d = st.columns(3)
    corr_plot(a, z, acf, "ACF Residual Standar")
    corr_plot(b, z**2, acf, "ACF Residual Kuadrat")
    qq_plot(d, z, "QQ-Plot Residual")

with tab3:
    n_train = int(len(price) * ratio_slider("ratio_eval"))
    actual, prev, dt = price[n_train:], price[n_train - 1:-1], date[n_train:]
    mu, sig, arima = rolling(price, n_train)
    preds = {**{f"ARMA-{k}": prev * np.exp(v / 100) for k, v in mu.items()},
             "ARIMA(2,1,2) baseline": arima, "Naive baseline": prev}
    st.info("Semua model dievaluasi secara one-step-ahead: prediksi = harga kemarin × exp(return prediksi / 100).")
    lines(dt, {"Aktual": actual, **preds}, "Aktual vs Prediksi Harga", "Rupiah")
    tab = pd.DataFrame({k: {"RMSE": np.sqrt(np.mean((actual - v) ** 2)),
                            "MAE": np.mean(abs(actual - v)),
                            "MAPE (%)": 100 * np.mean(abs(actual - v) / actual)}
                        for k, v in preds.items()}).T.sort_values("RMSE")
    st.subheader("Akurasi Harga")
    st.dataframe(tab.round(4))
    st.subheader("Uji Diebold-Mariano")
    rows = []
    for other in ["ARIMA(2,1,2) baseline", "Naive baseline"]:
        s, p = dm_test(actual - preds["ARMA-GARCH(1,1)"], actual - preds[other])
        rows.append({"Perbandingan": f"ARMA-GARCH(1,1) vs {other}", "DM": s, "p-value": p,
                     "Signifikan 5%": "Ya" if p < 0.05 else "Tidak"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    rt = r[n_train - 1:]
    lines(dt, {"|Return|": abs(rt), **sig}, "Prediksi Volatilitas dan Absolut Return", "%")
    allsig = {**sig, "Varians konstan": np.full(len(rt), np.sqrt(np.mean(r[:n_train - 1] ** 2)))}
    st.subheader("Akurasi Volatilitas")
    st.dataframe(pd.DataFrame({k: {"MSE": np.mean((rt**2 - s**2) ** 2),
                                   "QLIKE": np.mean(np.log(s**2) + rt**2 / s**2)}
                               for k, s in allsig.items()}).T.sort_values("QLIKE").round(5))

with tab4:
    n = st.slider("Horizon forecast (hari bursa)", 1, 30, 14)
    mean, sd, nu = future(r, n)
    center = np.cumsum(mean)
    total = np.sqrt(np.cumsum(sd**2))
    libur = ["2025-12-31", "2026-01-01", "2026-01-16", "2026-02-16", "2026-02-17"]
    fd = pd.bdate_range(date.iloc[-1] + pd.Timedelta(days=1), periods=n, freq="C", holidays=libur)
    out = pd.DataFrame({"Tanggal": fd.date, "Return (%)": mean, "SD (%)": sd,
                        "Harga": price[-1] * np.exp(center / 100)})
    fig = go.Figure()
    for level, color in [(95, "rgba(244,208,63,.3)"), (80, "rgba(230,126,34,.35)")]:
        k = stats.t.ppf(0.5 + level / 200, nu) * np.sqrt((nu - 2) / nu)
        lo, hi = (price[-1] * np.exp((center + s * k * total) / 100) for s in (-1, 1))
        out[f"Bawah {level}"], out[f"Atas {level}"] = lo, hi
        fig.add_scatter(x=fd, y=hi, mode="lines", line_width=0, showlegend=False)
        fig.add_scatter(x=fd, y=lo, mode="lines", line_width=0, fill="tonexty", fillcolor=color, name=f"Interval {level}%")
    fig.add_scatter(x=date.tail(23), y=price[-23:], name="Aktual")
    fig.add_scatter(x=[date.iloc[-1], *fd], y=[price[-1], *out["Harga"]], name="Forecast",
                    line_dash="dash")
    fig.update_layout(title=f"Forecast ARMA(0,5)-GARCH(1,1), {n} Hari Bursa", height=550)
    st.plotly_chart(fig)
    st.dataframe(out.round(3), hide_index=True)
    st.download_button("Unduh forecast (CSV)", out.to_csv(index=False), "forecast_ASII.csv")
    st.caption("Tanggal melewati akhir pekan dan libur BEI sampai Februari 2026. Bukan rekomendasi investasi.")

import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from arch import arch_model
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Dashboard Saham ASII", layout="wide")
DATA = "data/Data_Historis_ASII_Harian.xlsx"
REFIT = 20
VOL = {"GARCH(1,1)": dict(vol="GARCH", p=1, o=0, q=1),
       "EGARCH(1,1)": dict(vol="EGARCH", p=1, o=1, q=1),
       "GJR-GARCH(1,1)": dict(vol="GARCH", p=1, o=1, q=1)}


@st.cache_data
def load(file):
    d = pd.read_excel(file)
    d["Tanggal"] = pd.to_datetime(d["Tanggal"])
    d = d.dropna(subset=["Tanggal", "Terakhir"]).query("Terakhir > 0")
    return d.sort_values("Tanggal").drop_duplicates("Tanggal").reset_index(drop=True)


def garch(resid, spec):
    return arch_model(resid, mean="Zero", dist="t", rescale=False, **VOL[spec])


@st.cache_data(show_spinner="Menghitung rolling forecast (bisa beberapa menit)...")
def rolling(price, ratio):
    n_train = int(len(price) * ratio)
    ret = 100 * np.diff(np.log(price))  # ret[i-1] berpasangan dengan price[i]
    arima, mu = [], []
    sig = {k: [] for k in VOL}
    for start in range(n_train, len(price), REFIT):
        end = min(start + REFIT, len(price))
        # ARIMA(2,1,2) pada harga; parameter tetap di dalam satu blok
        fit = ARIMA(price[:start], order=(2, 1, 2)).fit()
        arima += list(fit.apply(price[:end]).predict(start=start, end=end - 1))
        # Mean MA(5), lalu varians pada residualnya
        r0, r1 = start - 1, end - 1
        ma = ARIMA(ret[:r0], order=(0, 0, 5)).fit()
        full = ma.apply(ret[:r1])
        mu += list(full.predict(start=r0, end=r1 - 1))
        for k in VOL:
            res = garch(full.resid, k).fit(last_obs=r0, disp="off")
            var = res.forecast(horizon=1, start=r0 - 1, reindex=False).variance
            sig[k] += list(np.sqrt(var.iloc[: r1 - r0, 0]))
    return np.array(arima), np.array(mu), {k: np.array(v) for k, v in sig.items()}


@st.cache_data
def future(price, h):
    f = ARIMA(price, order=(2, 1, 2)).fit().get_forecast(h)
    return (np.asarray(f.predicted_mean), np.asarray(f.conf_int(alpha=0.2)),
            np.asarray(f.conf_int(alpha=0.05)))


def lines(x, series, title, ytitle=""):
    fig = go.Figure([go.Scatter(x=x, y=y, name=k) for k, y in series.items()])
    fig.update_layout(title=title, yaxis_title=ytitle, hovermode="x unified")
    st.plotly_chart(fig)


def ratio_slider(key):
    # Nilai disamakan antara tab Return dan Evaluasi
    st.session_state.setdefault("ratio", 0.8)
    st.session_state[key] = st.session_state["ratio"]
    return st.slider("Porsi data training", 0.6, 0.9, step=0.05, key=key,
                     on_change=lambda: st.session_state.update(ratio=st.session_state[key]))


def dm_test(e1, e2):
    d = e1**2 - e2**2
    n = len(d)
    s = d.mean() / np.sqrt(d.var() / n) * np.sqrt((n - 1) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)


st.title("Dashboard Analisis Saham ASII")
df = load(DATA)

date, price = df["Tanggal"], df["Terakhir"].to_numpy(float)
ret = pd.Series(100 * np.diff(np.log(price)), index=date[1:])

c = st.columns(4)
c[0].metric("Harga terakhir", f"{price[-1]:,.0f}", f"{ret.iloc[-1]:.2f}%")
c[1].metric("Tertinggi (penutupan)", f"{price.max():,.0f}")
c[2].metric("Terendah (penutupan)", f"{price.min():,.0f}")
c[3].metric("Jumlah observasi", f"{len(df):,}")

st.markdown("""<style>
[role="tab"] {padding-left: 12px; padding-right: 12px;}
[role="tab"][aria-selected="true"] {background: #e2621b; color: white;}
[role="tab"][aria-selected="true"] p {color: white;}
</style>""", unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs(["Eksplorasi", "Return & Diagnostik",
                                  "Evaluasi Model", "Forecast"])

with tab1:
    if {"Pembukaan", "Tertinggi", "Terendah"} <= set(df.columns):
        fig = go.Figure(go.Candlestick(x=date, open=df.Pembukaan, high=df.Tertinggi,
                                       low=df.Terendah, close=price, name="ASII"))
        for w in (20, 50, 200):
            fig.add_scatter(x=date, y=df.Terakhir.rolling(w).mean(), name=f"MA{w}")
        fig.update_layout(title="Candlestick dan Moving Average", height=600)
        st.plotly_chart(fig)
    else:
        lines(date, {"Harga": price}, "Harga Penutupan")
    if "Vol." in df.columns:
        unit = {"K": 1e3, "M": 1e6, "B": 1e9}
        v = df["Vol."].astype(str).str.replace(",", ".")
        vol = pd.to_numeric(v.str.rstrip("KMB"), errors="coerce") * v.str[-1].map(unit).fillna(1)
        fig = go.Figure(go.Bar(x=date, y=vol))
        fig.update_layout(title="Volume Perdagangan")
        st.plotly_chart(fig)

with tab2:
    ratio = ratio_slider("ratio_return")
    lines(ret.index, {"Log return": ret}, "Log Return Harian", "%")
    lines(ret.index, {f"{w} hari": ret.rolling(w).std() for w in (20, 60)},
          "Volatilitas Historis Bergulir", "%")
    a, b = st.columns(2)
    fig = go.Figure(go.Histogram(x=ret, nbinsx=80, histnorm="probability density"))
    xs = np.linspace(ret.min(), ret.max(), 200)
    fig.add_scatter(x=xs, y=stats.norm.pdf(xs, ret.mean(), ret.std()), name="Normal")
    fig.update_layout(title="Distribusi Return")
    a.plotly_chart(fig)
    (tq, sq), (m, q, _) = stats.probplot(ret)
    fig = go.Figure([go.Scatter(x=tq, y=sq, mode="markers", name="Return"),
                     go.Scatter(x=tq, y=m * tq + q, name="Garis normal")])
    fig.update_layout(title="QQ-Plot Return")
    b.plotly_chart(fig)
    train = ret.iloc[: int(len(price) * ratio) - 1]
    bound = 1.96 / np.sqrt(len(train))
    for col, name, func in zip(st.columns(2), ["ACF", "PACF"], [acf, pacf]):
        fig = go.Figure(go.Bar(x=np.arange(1, 31), y=func(train, nlags=30)[1:]))
        fig.add_hline(y=bound, line_dash="dash")
        fig.add_hline(y=-bound, line_dash="dash")
        fig.update_layout(title=f"{name} Return Training")
        col.plotly_chart(fig)
    st.dataframe(ret.describe().to_frame("Return (%)").T)
    st.write(f"Skewness: {stats.skew(ret):.4f} | Kurtosis: {stats.kurtosis(ret, fisher=False):.4f} "
             f"| Jarque-Bera p-value: {stats.jarque_bera(ret).pvalue:.3g}")

with tab3:
    ratio = ratio_slider("ratio_eval")
    n_train = int(len(price) * ratio)
    actual, prev, dt = price[n_train:], price[n_train - 1:-1], date[n_train:]
    arima, mu, sig = rolling(price, ratio)
    preds = {"ARIMA(2,1,2)": arima, "ARMA-GARCH": prev * np.exp(mu / 100), "Naive": prev}
    lines(dt, {"Aktual": actual, **preds}, "Aktual vs Prediksi (one-step-ahead)", "Harga")
    lines(dt, {k: actual - v for k, v in preds.items()}, "Error Prediksi", "Rupiah")
    tab = pd.DataFrame({k: {"RMSE": np.sqrt(np.mean((actual - v) ** 2)),
                            "MAE": np.mean(abs(actual - v)),
                            "MAPE (%)": 100 * np.mean(abs(actual - v) / actual)}
                        for k, v in preds.items()}).T.sort_values("RMSE")
    st.subheader("Akurasi Harga")
    st.dataframe(tab)
    st.bar_chart(tab["RMSE"])
    st.subheader("Uji Diebold-Mariano")
    rows = []
    for x, y in [("ARMA-GARCH", "Naive"), ("ARIMA(2,1,2)", "Naive"),
                 ("ARMA-GARCH", "ARIMA(2,1,2)")]:
        s, p = dm_test(actual - preds[x], actual - preds[y])
        rows.append({"Perbandingan": f"{x} vs {y}", "Statistik": s, "p-value": p,
                     "Signifikan 5%": "Ya" if p < 0.05 else "Tidak"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    r = ret.to_numpy()[n_train - 1:]
    lines(dt, {"|Return|": abs(r), **sig}, "Prediksi Volatilitas", "%")
    allsig = {"Varians konstan": np.full(len(r), ret.iloc[:n_train - 1].std()), **sig}
    st.dataframe(pd.DataFrame({k: {"MSE": np.mean((r**2 - s**2) ** 2),
                                   "QLIKE": np.mean(np.log(s**2) + r**2 / s**2)}
                               for k, s in allsig.items()}).T.sort_values("QLIKE"))
    out = pd.DataFrame({"Tanggal": dt, "Aktual": actual, **preds})
    st.download_button("Unduh prediksi (CSV)", out.to_csv(index=False), "prediksi_testing.csv")

with tab4:
    h = st.slider("Horizon forecast (hari bursa)", 1, 30, 7)
    mean, i80, i95 = future(price, h)
    fd = pd.bdate_range(date.iloc[-1], periods=h + 1)[1:]
    fig = go.Figure()
    for ci, name, color in [(i95, "Interval 95%", "rgba(244,208,63,.35)"),
                            (i80, "Interval 80%", "rgba(230,126,34,.35)")]:
        fig.add_scatter(x=fd, y=ci[:, 1], line_width=0, showlegend=False)
        fig.add_scatter(x=fd, y=ci[:, 0], line_width=0, fill="tonexty",
                        fillcolor=color, name=name)
    fig.add_scatter(x=date.tail(60), y=price[-60:], name="Aktual")
    fig.add_scatter(x=[date.iloc[-1], *fd], y=[price[-1], *mean], name="Forecast")
    fig.update_layout(title=f"Forecast ARIMA(2,1,2), {h} Hari Bursa", height=550)
    st.plotly_chart(fig)
    out = pd.DataFrame({"Tanggal": fd.date, "Forecast": mean,
                        "Bawah 80": i80[:, 0], "Atas 80": i80[:, 1],
                        "Bawah 95": i95[:, 0], "Atas 95": i95[:, 1]})
    st.dataframe(out.round(2), hide_index=True)
    st.download_button("Unduh forecast (CSV)", out.to_csv(index=False), "forecast_ASII.csv")
    st.caption("Tanggal hanya melewati akhir pekan, belum memperhitungkan libur bursa. "
               "Bukan rekomendasi investasi.")

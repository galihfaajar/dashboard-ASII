# Dashboard Analisis Saham ASII
ARIMA, ARMA-GARCH, EGARCH, GJR-GARCH (Streamlit).

## Jalankan lokal
    pip install -r requirements.txt
    streamlit run app.py

## Deploy
1. Upload seluruh isi folder ini ke repository GitHub.
2. Buka share.streamlit.io, pilih Create app, pilih repo, branch `main`, file `app.py`.

## Catatan
Laporan asli memakai R (rugarch). Di Python, ARMA-GARCH diestimasi dua tahap
(MA(5) lalu GARCH pada residual dengan paket `arch`), sehingga angkanya bisa sedikit berbeda.

# ============================================================
# SARIMAX Forecast Studio - Jumlah Wisatawan Mancanegara
# ============================================================
import html
import warnings
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats

warnings.filterwarnings("ignore")

st.set_page_config(page_title="SARIMAX Forecast Studio", page_icon="📈", layout="wide")

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
NAVY, BIRU, CYAN, ORANYE, ABU = "#0f4c4a", "#0d9488", "#14b8a6", "#f97316", "#a8a29e"

# ---------------------------- Tampilan (CSS) ----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select {font-family:'Manrope', sans-serif;}
.stApp {background:#fbf7f0;}
.block-container {padding-top:2rem; max-width:1280px;}

/* Sidebar krem */
section[data-testid="stSidebar"] {background:#f3ebdd; border-right:1px solid #e3d6bd;}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] [role="radiogroup"] label p,
section[data-testid="stSidebar"] [data-testid="stCheckbox"] p,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary span {color:#44403c !important;}
section[data-testid="stSidebar"] [data-testid="stExpander"] {border:1px solid #dccfb6; border-radius:12px; background:#fbf7f0;}
.side-judul {font-weight:800; font-size:1rem; color:#0f4c4a; margin:1.2rem 0 .5rem 0;
  padding-bottom:6px; border-bottom:2px solid #f59e0b; display:inline-block;}
section[data-testid="stSidebar"] button[kind="primary"] {
  background:#0f766e; border:none; color:#fff; font-weight:800; border-radius:10px; padding:.6rem 0;}
section[data-testid="stSidebar"] button[kind="primary"]:hover {background:#115e59;}

/* Hero */
.hero {background-image:radial-gradient(circle at 92% 18%, rgba(251,191,36,.45), transparent 32%),
  linear-gradient(120deg,#0f766e 0%,#115e59 55%,#134e4a 100%);
  border-radius:28px; padding:36px 40px; box-shadow:0 14px 34px rgba(15,118,110,.25); margin-bottom:26px;}
.hero-eyebrow {color:#fcd34d; font-size:.72rem; font-weight:800; letter-spacing:.2em;}
.hero-title {color:#fff; font-size:2.3rem; font-weight:800; margin:.35rem 0 .3rem 0; line-height:1.15;}
.hero-sub {color:#ccfbf1; font-size:.98rem;}

/* Judul seksi */
.eyebrow {color:#0d9488; font-size:.72rem; font-weight:800; letter-spacing:.16em; margin-top:1.8rem; padding-left:17px;}
.judul {color:#1c1917; font-size:1.5rem; font-weight:800; margin:.1rem 0 .9rem 0;
  border-left:5px solid #f59e0b; padding-left:12px;}
.pill {display:inline-block; background:#fef3c7; color:#92400e; font-size:.85rem; font-weight:700;
  padding:3px 12px; border-radius:999px; margin-left:8px; vertical-align:middle;}

/* Kartu */
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:16px; margin-bottom:10px;}
.kartu {background:#fff; border-radius:14px; padding:16px 20px; border:1px solid #efe6d6;
  border-left:6px solid #0d9488; box-shadow:0 4px 14px rgba(120,90,40,.08);}
.grid .kartu:nth-child(4n+2) {border-left-color:#f59e0b;}
.grid .kartu:nth-child(4n+3) {border-left-color:#f97316;}
.grid .kartu:nth-child(4n+4) {border-left-color:#65a30d;}
.k-label {color:#78716c; font-size:.82rem; font-weight:600;}
.k-nilai {color:#134e4a; font-size:2rem; font-weight:800; margin-top:4px; line-height:1.2; word-break:break-word;}
.k-nilai.kecil {font-size:1.25rem; padding:.45rem 0;}
.k-sub {color:#a8a29e; font-size:.76rem; margin-top:2px;}
.catatan {color:#78716c; font-size:.85rem; margin:8px 0;}
</style>
""", unsafe_allow_html=True)


# ---------------------------- Fungsi bantu ----------------------------
def label_bulan(idx):
    return [f"{BULAN[t.month - 1]} {t.year}" for t in idx]


def evaluasi(y, f):
    y = np.asarray(y, dtype=float)
    f = np.asarray(f, dtype=float)
    e = y - f
    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e ** 2))
    mape = np.mean(np.abs(e) / np.where(y == 0, np.nan, np.abs(y))) * 100
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(e ** 2) / sst if sst > 0 else np.nan
    return {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape, "R²": r2}


def kategori_mape(m):  # Lewis (1982)
    if m < 10:
        return "Sangat baik (< 10%)"
    if m < 20:
        return "Baik (10–20%)"
    if m < 50:
        return "Layak (20–50%)"
    return "Buruk (> 50%)"


# ---------------------------- Estimasi OLS dua tahap (sama dengan Excel) ----------------------------
def poli_diff(d, D, s):
    """Koefisien polinomial (1-B)^d (1-B^s)^D : c[0]=1, c[k] untuk B^k."""
    c = np.array([1.0])
    for _ in range(int(d)):
        c = np.convolve(c, [1.0, -1.0])
    for _ in range(int(D)):
        c = np.convolve(c, np.r_[1.0, np.zeros(int(s) - 1), -1.0])
    return c


def diferensi(arr, c):
    arr = np.asarray(arr, dtype=float)
    n, L = len(arr), len(c) - 1
    out = np.full(arr.shape, np.nan)
    if n > L:
        out[L:] = sum(c[k] * arr[L - k:n - k] for k in range(L + 1))
    return out


def _reg2(t, Z, E, W, sp):
    r = []
    if sp["konst"]:
        r.append(1.0)
    r += list(W[t])
    r += [Z[t - j] for j in range(1, sp["p"] + 1)]
    r += [Z[t - sp["s"] * k] for k in range(1, sp["P"] + 1)]
    r += [E[t - j] for j in range(1, sp["q"] + 1)]
    r += [E[t - sp["s"] * k] for k in range(1, sp["Q"] + 1)]
    return r


def _tahap1_resid(model, Z, W):
    n, m, L = len(Z), model["m"], model["L"]
    E = np.full(n, np.nan)
    for t in range(L + m, n):
        row = [Z[t - j] for j in range(1, m + 1)] + list(W[t]) + ([1.0] if model["sp"]["konst"] else [])
        E[t] = Z[t] - np.dot(model["beta1"], row)
    return E


def fit_ols2(y, X, p, d, q, P, D, Q, s, nama_x=()):
    y = np.asarray(y, dtype=float)
    n = len(y)
    nx = 0 if X is None else np.asarray(X).shape[1]
    X = None if nx == 0 else np.asarray(X, dtype=float)
    c = poli_diff(d, D, s)
    L = len(c) - 1
    Z = diferensi(y, c)
    W = diferensi(X, c) if nx else np.zeros((n, 0))
    m = int(s) if s > 1 else 12
    konst = (d + D == 0)
    sp = dict(p=int(p), q=int(q), P=int(P), Q=int(Q), s=int(s), konst=konst)

    # ---- Tahap 1: regresi Zt pada Zt-1..Zt-m + w (tanpa konstanta) -> residual e ----
    t1 = np.arange(L + m, n)
    A = np.array([[Z[t - j] for j in range(1, m + 1)] + list(W[t]) + ([1.0] if konst else []) for t in t1])
    if len(t1) < A.shape[1] + 5:
        raise ValueError("Data latih terlalu sedikit untuk regresi tahap 1.")
    beta1 = np.linalg.lstsq(A, Z[t1], rcond=None)[0]
    model = dict(c=c, L=L, m=m, sp=sp, nx=nx, beta1=beta1)
    E = _tahap1_resid(model, Z, W)

    # ---- Tahap 2: regresi Zt pada w, Zt-1, Zt-12, e t-1, e t-12 (sampel bersama) ----
    t0 = L + m + max(int(s), int(q), int(Q) * int(s))
    t0 = max(t0, L + max(int(p), int(P) * int(s)))
    t2 = np.arange(t0, n)
    B = np.array([_reg2(t, Z, E, W, sp) for t in t2])
    k = B.shape[1]
    if len(t2) < k + 5:
        raise ValueError("Data latih terlalu sedikit untuk regresi tahap 2.")
    beta2 = np.linalg.lstsq(B, Z[t2], rcond=None)[0]
    e2 = Z[t2] - B @ beta2
    sse = float(np.sum(e2 ** 2))
    n2 = len(t2)
    sigma2 = sse / n2
    s2 = sse / (n2 - k)
    cov = s2 * np.linalg.inv(B.T @ B)
    se = np.sqrt(np.diag(cov))
    tval = beta2 / se
    pval = 2 * stats.t.sf(np.abs(tval), n2 - k)
    lnL = -n2 / 2 * (np.log(2 * np.pi) + np.log(sigma2) + 1)

    nama = (["Konstanta"] if konst else [])
    nama += [f"β{j + 1} ({nm})" for j, nm in enumerate(nama_x or [f"X{j+1}" for j in range(nx)])]
    nama += [f"φ{j} (AR {j})" for j in range(1, p + 1)]
    nama += [f"Φ{j} (AR musiman {j})" for j in range(1, P + 1)]
    nama += [f"θ{j} (MA {j}, koef. ê t−{j})" for j in range(1, q + 1)]
    nama += [f"Θ{j} (MA musiman {j}, koef. ê t−{j * s})" for j in range(1, Q + 1)]
    tabel = pd.DataFrame({"Koefisien": beta2, "Std. Error": se, "t hitung": tval, "p-value": pval}, index=nama)

    model.update(beta2=beta2, tabel=tabel, resid=e2, n2=n2, k=k, sigma2=sigma2, sse=sse,
                 lnL=lnL, aic=2 * (k + 1) - 2 * lnL, bic=(k + 1) * np.log(n2) - 2 * lnL,
                 t0=t0, resid_tahap1=E, beta1_nama=[f"Zt-{j}" for j in range(1, m + 1)] + list(nama_x or []),
                 d=int(d), D=int(D))
    return model


def pred_satu_langkah(model, y, X, n0):
    """Prediksi Y untuk t >= n0 memakai data aktual sampai t-1 (y, X = seluruh data aktual)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    c, L, sp = model["c"], model["L"], model["sp"]
    Z = diferensi(y, c)
    W = diferensi(np.asarray(X, dtype=float), c) if model["nx"] else np.zeros((n, 0))
    E = _tahap1_resid(model, Z, W)
    out = []
    for t in range(n0, n):
        zhat = float(np.dot(model["beta2"], _reg2(t, Z, E, W, sp)))
        out.append(zhat - sum(c[k] * y[t - k] for k in range(1, L + 1)))
    return np.array(out)


def _psi(model, h):
    sp, c = model["sp"], model["c"]
    b = model["beta2"]
    i = (1 if sp["konst"] else 0) + model["nx"]
    ar = np.zeros(max(sp["p"], sp["P"] * sp["s"]) + 1)
    ar[0] = 1.0
    for j in range(1, sp["p"] + 1):
        ar[j] -= b[i + j - 1]
    i += sp["p"]
    for k in range(1, sp["P"] + 1):
        ar[k * sp["s"]] -= b[i + k - 1]
    i += sp["P"]
    ma = np.zeros(max(sp["q"], sp["Q"] * sp["s"]) + 1)
    ma[0] = 1.0
    for j in range(1, sp["q"] + 1):
        ma[j] += b[i + j - 1]
    i += sp["q"]
    for k in range(1, sp["Q"] + 1):
        ma[k * sp["s"]] += b[i + k - 1]
    ar_full = np.convolve(ar, c)
    psi = np.zeros(h)
    for j in range(h):
        v = ma[j] if j < len(ma) else 0.0
        for k in range(1, min(j, len(ar_full) - 1) + 1):
            v -= ar_full[k] * psi[j - k]
        psi[j] = v
    return psi


def pred_multi(model, y_known, X_full, h):
    """Prediksi rekursif h langkah dari akhir y_known. X_full: eksogen sepanjang len(y_known)+h."""
    y_known = np.asarray(y_known, dtype=float)
    n = len(y_known)
    N = n + h
    c, L, sp = model["c"], model["L"], model["sp"]
    Zk = diferensi(y_known, c)
    Wk = diferensi(np.asarray(X_full, dtype=float), c) if model["nx"] else np.zeros((N, 0))
    Ek = _tahap1_resid(model, Zk, Wk[:n])
    Z = np.full(N, np.nan)
    Z[:n] = Zk
    E = np.zeros(N)
    E[:n] = np.nan_to_num(Ek)
    Y = np.r_[y_known, np.full(h, np.nan)]
    for t in range(n, N):
        zhat = float(np.dot(model["beta2"], _reg2(t, Z, E, Wk, sp)))
        Z[t] = zhat
        Y[t] = zhat - sum(c[k] * Y[t - k] for k in range(1, L + 1))
    psi = _psi(model, h)
    se = np.sqrt(model["sigma2"] * np.cumsum(psi ** 2))
    return Y[n:], se


def buat_exog_masa_depan(hist, h, metode):
    idx = pd.date_range(hist.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    out = pd.DataFrame(index=idx, columns=hist.columns, dtype=float)
    for c in hist.columns:
        if metode == "Sama dengan bulan yang sama tahun lalu":
            ref = hist[c].iloc[-12:].values
            out[c] = [ref[i % len(ref)] for i in range(h)]
        elif metode == "Rata-rata 12 bulan terakhir":
            out[c] = hist[c].iloc[-12:].mean()
        else:
            out[c] = hist[c].iloc[-1]
    return out


def fmt_angka(x, d=2):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def nama_model(o, so):
    return f"SARIMAX({o[0]},{o[1]},{o[2]})({so[0]},{so[1]},{so[2]})[{so[3]}]"


def seksi(eyebrow, judul, pill=None):
    p = f'<span class="pill">{html.escape(pill)}</span>' if pill else ""
    st.markdown(f'<div class="eyebrow">{html.escape(eyebrow)}</div><div class="judul">{html.escape(judul)}{p}</div>',
                unsafe_allow_html=True)


def kartu(label, nilai, sub=None, kecil=False):
    s = f'<div class="k-sub">{html.escape(str(sub))}</div>' if sub else ""
    k = " kecil" if kecil else ""
    return (f'<div class="kartu"><div class="k-label">{html.escape(str(label))}</div>'
            f'<div class="k-nilai{k}">{html.escape(str(nilai))}</div>{s}</div>')


def baris_kartu(items):
    st.markdown('<div class="grid">' + "".join(items) + "</div>", unsafe_allow_html=True)


def tata_letak(fig, tinggi=440):
    fig.update_layout(template="plotly_white", height=tinggi, hovermode="x unified",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(family="Manrope, sans-serif"))
    return fig


# ---------------------------- Hero ----------------------------
st.markdown("""
<div class="hero">
  <div class="hero-eyebrow">TIME SERIES ANALYTICS · WISATAWAN MANCANEGARA</div>
  <div class="hero-title">SARIMAX Forecast Studio</div>
  <div class="hero-sub">Eksplorasi parameter model, evaluasi prediksi, dan proyeksi kunjungan wisatawan mancanegara dalam satu dashboard.</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------- Sidebar: data ----------------------------
st.sidebar.markdown('<div class="side-judul">📂 Data Kunjungan</div>', unsafe_allow_html=True)
sumber = st.sidebar.radio("Pilih sumber data", ["Data bawaan", "Unggah CSV/Excel", "Input manual"])

if sumber == "Unggah CSV/Excel":
    up = st.sidebar.file_uploader("Upload CSV / Excel", type=["csv", "xlsx", "xls"])
    if up is None:
        st.info("⬅️ Upload file data di sidebar, atau pilih sumber data lain.")
        st.stop()
    if up.name.lower().endswith(".csv"):
        df_raw = pd.read_csv(up)
    else:
        xl = pd.ExcelFile(up)
        sheet = st.sidebar.selectbox("Sheet", xl.sheet_names)
        hdr = st.sidebar.number_input("Baris header (mulai dari 1)", 1, 100, 1)
        df_raw = pd.read_excel(xl, sheet_name=sheet, header=int(hdr) - 1)
elif sumber == "Input manual":
    with st.expander("✍️ Input data manual (edit / tambah baris)", expanded=True):
        awal = pd.read_csv("data_wisman.csv", parse_dates=["Tanggal"])
        df_raw = st.data_editor(awal, num_rows="dynamic", hide_index=True, width="stretch", key="manual",
                                column_config={"Tanggal": st.column_config.DateColumn("Tanggal", format="YYYY-MM-DD")})
else:
    df_raw = pd.read_csv("data_wisman.csv")

df_raw.columns = [str(c).strip() for c in df_raw.columns]
df_raw = df_raw.dropna(how="all").reset_index(drop=True)
cols = list(df_raw.columns)
num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df_raw[c])]
if len(num_cols) == 0:
    st.error("Tidak ada kolom numerik di data. Periksa file / baris header.")
    st.stop()

tgl_opsi = ["(buat otomatis)"] + cols
tgl_default = 0
for i, c in enumerate(cols):
    if any(k in c.lower() for k in ["tanggal", "date", "periode", "waktu"]) and not pd.api.types.is_numeric_dtype(df_raw[c]):
        tgl_default = i + 1
        break
tgl_col = st.sidebar.selectbox("Kolom tanggal", tgl_opsi, index=tgl_default)
if tgl_col == "(buat otomatis)":
    tgl_awal = st.sidebar.date_input("Tanggal awal data (bulanan)", value=date(2016, 1, 1))

y_col = st.sidebar.selectbox("Variabel dependen (Y)", num_cols, index=0)
ex_opsi = [c for c in num_cols if c != y_col]
ex_default = [c for c in ex_opsi if c.strip("() ").upper() in ("X1", "X2")]
ex_cols = st.sidebar.multiselect("Variabel eksogen (X)", ex_opsi, default=ex_default)

# ---- Siapkan data ----
if tgl_col == "(buat otomatis)":
    idx = pd.date_range(pd.Timestamp(tgl_awal), periods=len(df_raw), freq="MS")
else:
    idx = pd.to_datetime(df_raw[tgl_col], errors="coerce")
    if idx.isna().any():
        st.error(f"Kolom '{tgl_col}' tidak bisa dibaca sebagai tanggal. Pilih kolom lain atau '(buat otomatis)'.")
        st.stop()

data = df_raw[[y_col] + ex_cols].apply(pd.to_numeric, errors="coerce")
data.index = pd.DatetimeIndex(idx).to_period("M").to_timestamp()
data = data.sort_index()
if data.index.duplicated().any():
    st.error("Ada tanggal/bulan ganda pada data. Pastikan satu baris = satu bulan.")
    st.stop()
data = data.asfreq("MS")
n_hilang = int(data.isna().sum().sum())
if n_hilang > 0:
    data = data.interpolate(limit_direction="both")
data.index.name = "Tanggal"
n = len(data)
if n < 30:
    st.error("Data terlalu sedikit (minimal 30 bulan).")
    st.stop()

# ---------------------------- Sidebar: model ----------------------------
st.sidebar.markdown('<div class="side-judul">⚙️ Pengaturan Model</div>', unsafe_allow_html=True)
OPSI_SPLIT = {"90:10": 0.10, "80:20": 0.20, "70:30": 0.30, "60:40": 0.40}
skenario = st.sidebar.selectbox("Pembagian data latih : data uji", list(OPSI_SPLIT) + ["Kustom (jumlah bulan uji)"])
max_uji = n - 24
if skenario.startswith("Kustom"):
    uji = st.sidebar.number_input("Jumlah bulan data uji", 1, max_uji, min(12, max_uji))
    skenario_label = f"Kustom · {uji} bln"
else:
    uji = int(min(max(round(n * OPSI_SPLIT[skenario]), 1), max_uji))
    skenario_label = skenario
uji = int(uji)
latih = n - uji

c1, c2, c3 = st.sidebar.columns(3)
p = c1.number_input("p (AR)", 0, 5, 1)
d = c2.number_input("d (diff)", 0, 2, 1)
q = c3.number_input("q (MA)", 0, 5, 0)
with st.sidebar.expander("Parameter musiman (P, D, Q, s)", expanded=True):
    c4, c5, c6, c7 = st.columns(4)
    P = c4.number_input("P", 0, 3, 0)
    D = c5.number_input("D", 0, 1, 1)
    Q = c6.number_input("Q", 0, 3, 1)
    s = c7.number_input("s", 1, 24, 12)

h = st.sidebar.slider("Jumlah bulan untuk diramalkan", 1, 36, 12)
refit_full = st.sidebar.checkbox("Latih ulang dengan seluruh data (latih + uji) untuk forecast", value=True)
jalankan = st.sidebar.button("🚀 Jalankan Evaluasi", type="primary", width="stretch")

order = (int(p), int(d), int(q))
sorder = (int(P), int(D), int(Q), int(s))
signature = (sumber, y_col, tuple(ex_cols), n, uji, order, sorder, bool(refit_full), float(data[y_col].sum()))

# ---------------------------- Jalankan model ----------------------------
if jalankan or not st.session_state.get("sudah_coba"):
    st.session_state["sudah_coba"] = True
    ydat = data[y_col]
    yv = ydat.values
    Xv = data[ex_cols].values if ex_cols else None
    ytr, yte = ydat.iloc[:latih], ydat.iloc[latih:]
    Xte = data[ex_cols].iloc[latih:] if ex_cols else None
    try:
        with st.spinner("Mengestimasi model (OLS dua tahap)..."):
            mdl = fit_ols2(yv[:latih], None if Xv is None else Xv[:latih], *order, *sorder, nama_x=ex_cols)
            one = pred_satu_langkah(mdl, yv, Xv, latih)
            mul, se_mul = pred_multi(mdl, yv[:latih], Xv, uji)
            se_one = np.full(uji, np.sqrt(mdl["sigma2"]))
            mdl_full = fit_ols2(yv, Xv, *order, *sorder, nama_x=ex_cols) if refit_full else mdl
        st.session_state["hasil"] = dict(
            sig=signature, model=mdl, model_full=mdl_full, ytr=ytr, yte=yte, Xte=Xte,
            pred={"Multi-langkah": mul, "Satu langkah": one},
            ci={"Multi-langkah": np.c_[mul - 1.96 * se_mul, mul + 1.96 * se_mul],
                "Satu langkah": np.c_[one - 1.96 * se_one, one + 1.96 * se_one]},
            order=order, sorder=sorder, ex_cols=list(ex_cols), y_col=y_col, latih=latih, uji=uji,
            refit_full=refit_full, skenario=skenario_label, sumber=sumber, n=n, data=data.copy(),
        )
    except Exception as e:
        st.session_state.pop("hasil", None)
        st.error(f"Model gagal dijalankan: {e}")

hasil = st.session_state.get("hasil")
basi = hasil is not None and hasil["sig"] != signature

# ---------------------------- Ringkasan model ----------------------------
seksi("KONFIGURASI AKTIF", "Ringkasan model")
if hasil is None:
    st.info("Atur parameter di sidebar, lalu klik **🚀 Jalankan Evaluasi**.")
else:
    o, so = hasil["order"], hasil["sorder"]
    baris_kartu([
        kartu("Model SARIMAX", nama_model(o, so), kecil=True),
        kartu("Skenario", hasil["skenario"]),
        kartu("Data latih", f"{hasil['latih']} observasi"),
        kartu("Data uji", f"{hasil['uji']} observasi"),
    ])
    xtxt = ", ".join(hasil["ex_cols"]) if hasil["ex_cols"] else "tanpa variabel eksogen"
    st.markdown(
        f'<div class="catatan">Sumber data: <b>{html.escape(hasil["sumber"])}</b> · Total data: {hasil["n"]} observasi · '
        f'Parameter p={o[0]}, d={o[1]}, q={o[2]}; P={so[0]}, D={so[1]}, Q={so[2]}, s={so[3]} · Eksogen: {html.escape(xtxt)} · Estimasi: OLS dua tahap</div>',
        unsafe_allow_html=True)
    st.markdown(
        f'Model aktif <span class="pill">{nama_model(o, so)}</span> &nbsp; Evaluasi menggunakan skenario '
        f'<b>{html.escape(hasil["skenario"])}</b>. Ubah parameter pada panel kiri lalu tekan tombol evaluasi untuk memperbarui hasil.',
        unsafe_allow_html=True)
    if basi:
        st.warning("Pengaturan di sidebar sudah berubah. Klik **🚀 Jalankan Evaluasi** untuk memperbarui hasil.")

if hasil is not None:
    yte = hasil["yte"]
    # ---------------------------- Hasil evaluasi ----------------------------
    seksi("PERFORMA MODEL", "Hasil evaluasi", nama_model(hasil["order"], hasil["sorder"]))
    mode = st.radio("Metode peramalan data uji", ["Multi-langkah", "Satu langkah"], horizontal=True, key="mode",
                    help="Satu langkah: tiap bulan diprediksi memakai data aktual bulan-bulan sebelumnya. "
                         "Multi-langkah: seluruh data uji diprediksi sekaligus hanya dari data latih.")
    pr = hasil["pred"][mode]
    m = evaluasi(yte.values, pr)
    baris_kartu([
        kartu("MAE", fmt_angka(m["MAE"], 0), "rata-rata galat absolut"),
        kartu("RMSE", fmt_angka(m["RMSE"], 0), "akar rata-rata galat kuadrat"),
        kartu("MAPE", f"{fmt_angka(m['MAPE (%)'], 2)}%", kategori_mape(m["MAPE (%)"])),
        kartu("R²", fmt_angka(m["R²"], 4), "koefisien determinasi"),
    ])
    with st.expander("Bandingkan kedua metode peramalan"):
        tb = pd.DataFrame({k_: evaluasi(yte.values, v) for k_, v in hasil["pred"].items()}).T
        tb["Kategori MAPE"] = tb["MAPE (%)"].apply(kategori_mape)
        st.dataframe(tb.style.format({"MAE": "{:,.2f}", "RMSE": "{:,.2f}", "MAPE (%)": "{:.2f}", "R²": "{:.4f}"}),
                     width="stretch")
        st.caption("Model dilatih hanya dengan data latih; evaluasi dihitung pada data uji.")

    # ---------------------------- Grafik ----------------------------
    seksi("VISUALISASI", "Grafik data aktual vs prediksi")
    tampil_ci = st.checkbox("Tampilkan interval kepercayaan 95%", value=False)
    ytr = hasil["ytr"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ytr.index, y=ytr.values, name="Data latih", line=dict(color=ABU)))
    fig.add_trace(go.Scatter(x=yte.index, y=yte.values, name="Data uji (aktual)", line=dict(color=NAVY, width=3)))
    fig.add_trace(go.Scatter(x=yte.index, y=pr, name=f"Prediksi ({mode})", mode="lines+markers",
                             line=dict(color=ORANYE, width=3, dash="dash")))
    if tampil_ci:
        ci = hasil["ci"][mode]
        fig.add_trace(go.Scatter(x=yte.index, y=ci[:, 1], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=yte.index, y=ci[:, 0], fill="tonexty", fillcolor="rgba(245,158,11,0.15)",
                                 line=dict(width=0), name="Interval 95%", hoverinfo="skip"))
    fig.update_layout(xaxis_title="Periode", yaxis_title=hasil["y_col"])
    st.plotly_chart(tata_letak(fig, 460), width="stretch")

    err = yte.values - pr
    fig2 = go.Figure(go.Bar(x=label_bulan(yte.index), y=err, marker_color=np.where(err >= 0, CYAN, "#ef4444")))
    fig2.update_layout(yaxis_title="Galat (Aktual − Prediksi)", title=dict(text="Galat data uji", font=dict(size=14)))
    st.plotly_chart(tata_letak(fig2, 280), width="stretch")

    # ---------------------------- Detail pengujian ----------------------------
    seksi("RINCIAN", "Detail pengujian", mode)
    det = pd.DataFrame({"Periode": label_bulan(yte.index), "Aktual": yte.values, "Prediksi": pr})
    det["Galat"] = det["Aktual"] - det["Prediksi"]
    det["|Galat|"] = det["Galat"].abs()
    det["Galat²"] = det["Galat"] ** 2
    det["APE (%)"] = det["|Galat|"] / det["Aktual"] * 100
    for c in hasil["ex_cols"]:
        det[c] = hasil["Xte"][c].values
    st.dataframe(det.style.format({"Aktual": "{:,.0f}", "Prediksi": "{:,.2f}", "Galat": "{:,.2f}", "|Galat|": "{:,.2f}",
                                   "Galat²": "{:,.0f}", "APE (%)": "{:.2f}"}),
                 width="stretch", hide_index=True)
    rata = det[["|Galat|", "Galat²", "APE (%)"]].mean()
    st.markdown(f'<div class="catatan"><b>MAE</b> = {fmt_angka(rata["|Galat|"])} · <b>MSE</b> = '
                f'{fmt_angka(rata["Galat²"], 0)} · <b>MAPE</b> = {fmt_angka(rata["APE (%)"])}%</div>',
                unsafe_allow_html=True)
    st.download_button("⬇️ Unduh detail pengujian (CSV)", det.to_csv(index=False).encode("utf-8"),
                       "detail_pengujian.csv", "text/csv")

    # ---------------------------- Forecast ----------------------------
    seksi("PROYEKSI", f"Forecast {h} bulan ke depan")
    mdl_f, ex, dh = hasil["model_full"], hasil["ex_cols"], hasil["data"]
    st.caption("Model untuk peramalan: " + ("koefisien OLS dua tahap dilatih ulang dengan seluruh data." if hasil["refit_full"]
               else "koefisien dari data latih, peramalan dimulai dari data terakhir."))
    Xf = None
    if ex:
        metode = st.radio("Cara mengisi nilai variabel eksogen (X) pada bulan-bulan ke depan",
                          ["Sama dengan bulan yang sama tahun lalu", "Rata-rata 12 bulan terakhir", "Sama dengan nilai terakhir"],
                          horizontal=True)
        base = buat_exog_masa_depan(dh[ex], h, metode)
        tampil = base.copy()
        tampil.insert(0, "Periode", label_bulan(base.index))
        with st.expander("Nilai X ke depan (bisa diedit langsung)"):
            edit = st.data_editor(tampil, hide_index=True, width="stretch", disabled=["Periode"],
                                  key=f"fx_{metode}_{h}_{id(mdl_f)}")
        Xf = pd.DataFrame(edit[ex].astype(float).values, index=base.index, columns=ex)
    try:
        y_all = dh[hasil["y_col"]].values
        X_full = np.vstack([dh[ex].values, Xf.values]) if ex else None
        mean_v, se_v = pred_multi(mdl_f, y_all, X_full, h)
        fidx = pd.date_range(dh.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
        mean = pd.Series(mean_v, index=fidx)
        ci = pd.DataFrame({"lo": mean_v - 1.96 * se_v, "hi": mean_v + 1.96 * se_v}, index=fidx)
        tab_fc = pd.DataFrame({"Periode": label_bulan(fidx), "Forecast": mean.values,
                               "Batas bawah 95%": ci.iloc[:, 0].values, "Batas atas 95%": ci.iloc[:, 1].values})
        hist = dh[hasil["y_col"]].iloc[-36:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Aktual", line=dict(color=NAVY, width=3)))
        fig.add_trace(go.Scatter(x=fidx, y=ci.iloc[:, 1].values, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fidx, y=ci.iloc[:, 0].values, fill="tonexty", fillcolor="rgba(6,182,212,0.15)",
                                 line=dict(width=0), name="Interval 95%", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fidx, y=mean.values, name="Forecast", mode="lines+markers",
                                 line=dict(color=CYAN, width=3, dash="dash")))
        fig.update_layout(yaxis_title=hasil["y_col"])
        st.plotly_chart(tata_letak(fig, 440), width="stretch")
        st.dataframe(tab_fc.style.format({"Forecast": "{:,.0f}", "Batas bawah 95%": "{:,.0f}", "Batas atas 95%": "{:,.0f}"}),
                     width="stretch", hide_index=True)
        st.download_button("⬇️ Unduh hasil forecast (CSV)", tab_fc.to_csv(index=False).encode("utf-8"),
                           "hasil_forecast.csv", "text/csv")
    except Exception as e:
        st.error(f"Forecast gagal: {e}")

    # ---------------------------- Konfigurasi model ----------------------------
    seksi("DETAIL TEKNIS", "Konfigurasi model")
    mdl = hasil["model"]
    o, so = hasil["order"], hasil["sorder"]
    cfg = pd.DataFrame({
        "Pengaturan": ["Model", "Metode estimasi", "Variabel dependen (Y)", "Variabel eksogen (X)", "Jumlah data", "Data latih",
                       "Data uji", "Skenario", "Orde nonmusiman (p, d, q)", "Orde musiman (P, D, Q)", "Periode musiman (s)",
                       "Jumlah bulan diramalkan", "Latih ulang seluruh data"],
        "Nilai": [nama_model(o, so), "OLS dua tahap (regresi AR(s)+X → residual → regresi tahap 2)", hasil["y_col"],
                  ", ".join(hasil["ex_cols"]) or "-", n, hasil["latih"], hasil["uji"], hasil["skenario"], str(o), str(so[:3]),
                  so[3], h, "Ya" if hasil["refit_full"] else "Tidak"],
    })
    cfg["Nilai"] = cfg["Nilai"].astype(str)
    st.dataframe(cfg, hide_index=True, width="stretch")

    st.markdown("**Estimasi koefisien tahap 2 (data latih)**")
    st.dataframe(mdl["tabel"].style.format({"Koefisien": "{:,.4f}", "Std. Error": "{:,.4f}", "t hitung": "{:.4f}",
                                            "p-value": "{:.4f}"}), width="stretch")
    baris_kartu([kartu("n (sampel tahap 2)", mdl["n2"]), kartu("σ̂² (varians galat)", fmt_angka(mdl["sigma2"], 0)),
                 kartu("AIC", fmt_angka(mdl["aic"], 2)), kartu("BIC", fmt_angka(mdl["bic"], 2)),
                 kartu("ln(L)", fmt_angka(mdl["lnL"], 2))])
    with st.expander("Koefisien regresi tahap 1 (AR(s) + X pada Zt)"):
        t1 = pd.DataFrame({"Koefisien": mdl["beta1"]}, index=mdl["beta1_nama"][:len(mdl["beta1"])])
        st.dataframe(t1.style.format("{:,.6f}"), width="stretch")
        st.caption("Zt = data setelah differencing (d dan D). Residual tahap 1 (ê) dipakai sebagai suku MA pada tahap 2.")

    st.markdown("**Uji diagnostik residual – Ljung-Box** (H0: residual tidak berautokorelasi)")
    resid = mdl["resid"]
    k_arma = o[0] + o[2] + so[0] + so[2]
    lags = [l for l in range(1, 25) if l < len(resid) // 2][:24]
    if lags:
        q_stat = acorr_ljungbox(resid, lags=lags, return_df=True)["lb_stat"].values
        lb = pd.DataFrame({"Lag": lags, "Statistik Q": q_stat})
        lb["df"] = lb["Lag"] - k_arma
        lb["P-value"] = [stats.chi2.sf(q_, df_) if df_ > 0 else np.nan for q_, df_ in zip(lb["Statistik Q"], lb["df"])]
        lb["Kesimpulan"] = ["df ≤ 0" if df_ <= 0 else ("Tidak ada autokorelasi" if p_ > 0.05 else "Ada autokorelasi")
                            for p_, df_ in zip(lb["P-value"], lb["df"])]
        with st.expander("Tabel Ljung-Box per lag"):
            st.dataframe(lb.style.format({"Statistik Q": "{:.4f}", "P-value": "{:.4f}"}, na_rep="-"),
                         hide_index=True, width="stretch")
        valid = lb.dropna(subset=["P-value"])
        if len(valid):
            mn = valid.loc[valid["P-value"].idxmin()]
            st.markdown(f'<div class="catatan">p-value terkecil = <b>{mn["P-value"]:.4f}</b> pada lag {int(mn["Lag"])} → '
                        f'<b>{"masih ada autokorelasi" if mn["P-value"] <= 0.05 else "tidak ada autokorelasi"}</b> pada residual.</div>',
                        unsafe_allow_html=True)

# ---------------------------- Data dinamis ----------------------------
seksi("DATA DINAMIS", "Data yang dipakai")
st.markdown(f'<div class="catatan">Sumber: <b>{html.escape(sumber)}</b> · <b>{n}</b> observasi · '
            f'{label_bulan(data.index[:1])[0]} – {label_bulan(data.index[-1:])[0]} · '
            f'Latih {latih} bulan · Uji {uji} bulan (sesuai pengaturan sidebar)</div>', unsafe_allow_html=True)
if n_hilang:
    st.warning(f"{n_hilang} nilai kosong diisi dengan interpolasi linear.")
tampil = data.copy()
tampil.insert(0, "Periode", label_bulan(data.index))
tampil["Set"] = ["Latih"] * latih + ["Uji"] * uji
st.dataframe(tampil.reset_index(drop=True), width="stretch", hide_index=True)

fig = go.Figure()
fig.add_trace(go.Scatter(x=data.index[:latih], y=data[y_col].iloc[:latih], name="Latih", line=dict(color=ABU)))
fig.add_trace(go.Scatter(x=data.index[latih - 1:], y=data[y_col].iloc[latih - 1:], name="Uji", line=dict(color=NAVY, width=3)))
fig.update_layout(yaxis_title=y_col)
st.plotly_chart(tata_letak(fig, 330), width="stretch")
with st.expander("Statistik deskriptif"):
    st.dataframe(data.describe().T, width="stretch")

"""
GlucoCalib - Glucose Sensor Calibration Tool (versi tampilan berwarna)
Model: Regresi linier sederhana  Glukosa = b0 + b1 * Tegangan
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

# ------------------------------------------------------------------
# KONFIGURASI
# ------------------------------------------------------------------
st.set_page_config(page_title="GlucoCalib", page_icon="🩸", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "data_kalibrasi.csv"
COL_X = "Tegangan (mV)"
COL_Y = "Kadar Glukosa (mg/dL)"

# Palet warna
NAVY = "#0B3C5D"
TEAL = "#0F9D8A"
BLUE = "#1E88E5"
GREEN = "#2E9E5B"
AMBER = "#F5A623"
RED = "#E5484D"
INK = "#1F2D3D"

STATUS_STYLE = {
    "Hipoglikemia (Rendah)": ("#E5484D", "#FFE9EA", "⬇️"),
    "Normal": ("#2E9E5B", "#E3F6EA", "✅"),
    "Prediabetes": ("#D98200", "#FFF1D6", "⚠️"),
    "Tinggi (Diabetes)": ("#C62828", "#FFE3E3", "🚨"),
}

# ------------------------------------------------------------------
# CSS KUSTOM
# ------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    .stApp {{
        background: linear-gradient(180deg, #F2F9FB 0%, #FFFFFF 40%);
    }}
    .block-container {{ padding-top: 1.5rem; }}

    /* Header */
    .hero {{
        background: linear-gradient(120deg, {NAVY} 0%, {TEAL} 100%);
        border-radius: 20px;
        padding: 28px 34px;
        color: white;
        margin-bottom: 22px;
        box-shadow: 0 8px 24px rgba(11,60,93,0.25);
    }}
    .hero h1 {{ color: white; margin: 0; font-size: 2.4rem; letter-spacing: 0.5px; }}
    .hero p {{ color: #D7F3EE; margin: 6px 0 0 0; font-size: 1.05rem; }}

    /* Kartu metrik */
    .kpi {{
        border-radius: 16px;
        padding: 16px 18px;
        color: white;
        box-shadow: 0 4px 14px rgba(0,0,0,0.12);
    }}
    .kpi .label {{ font-size: 0.85rem; opacity: 0.9; }}
    .kpi .value {{ font-size: 1.7rem; font-weight: 700; line-height: 1.2; }}
    .kpi .sub {{ font-size: 0.78rem; opacity: 0.85; }}
    .k1 {{ background: linear-gradient(135deg, #1E88E5, #1565C0); }}
    .k2 {{ background: linear-gradient(135deg, #0F9D8A, #0A7566); }}
    .k3 {{ background: linear-gradient(135deg, #8E44AD, #6C3483); }}
    .k4 {{ background: linear-gradient(135deg, #F5A623, #D98200); }}

    /* Kartu hasil prediksi */
    .result {{
        border-radius: 18px;
        padding: 22px;
        text-align: center;
        border: 2px solid;
        margin-top: 10px;
    }}
    .result .big {{ font-size: 2.8rem; font-weight: 800; line-height: 1.1; }}
    .result .unit {{ font-size: 1rem; font-weight: 500; }}
    .result .badge {{
        display: inline-block; margin-top: 10px; padding: 6px 16px;
        border-radius: 999px; color: white; font-weight: 700;
    }}
    .result .range {{ margin-top: 10px; font-size: 0.9rem; color: {INK}; }}

    .idle {{
        border-radius: 18px; padding: 22px; text-align: center;
        background: #EAF4FB; border: 2px dashed {BLUE}; color: {NAVY};
        margin-top: 10px;
    }}

    /* Rumus */
    .formula {{
        background: white; border-left: 6px solid {TEAL};
        border-radius: 10px; padding: 14px 20px; margin: 18px 0 6px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        font-size: 1.15rem; color: {NAVY};
    }}

    /* Tab */
    .stTabs [data-baseweb="tab-list"] {{ gap: 8px; }}
    .stTabs [data-baseweb="tab"] {{
        background: #E3F1F6; border-radius: 10px 10px 0 0;
        padding: 10px 20px; font-weight: 600;
    }}
    .stTabs [aria-selected="true"] {{
        background: {TEAL}; color: white !important;
    }}

    /* Tombol */
    .stButton > button, .stFormSubmitButton > button {{
        background: linear-gradient(120deg, {TEAL}, {BLUE});
        color: white; border: none; border-radius: 12px;
        font-weight: 700; padding: 0.6rem 1rem; width: 100%;
    }}
    .stButton > button:hover, .stFormSubmitButton > button:hover {{
        filter: brightness(1.1); color: white;
    }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0B3C5D 0%, #0F6E7A 100%);
    }}
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown p {{ color: #EAF7F8; }}
    /* Kotak upload dan pesan info/error tetap berteks gelap agar terbaca */
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section,
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section *,
    [data-testid="stSidebar"] [data-testid="stAlert"],
    [data-testid="stSidebar"] [data-testid="stAlert"] * {{ color: {NAVY} !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# FUNGSI BANTU
# ------------------------------------------------------------------
@st.cache_data
def load_default_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def fit_model(x: np.ndarray, y: np.ndarray) -> dict:
    """Fit regresi linier & hitung statistik utama + tabel ANOVA regresi."""
    n = len(x)
    res = stats.linregress(x, y)
    y_hat = res.intercept + res.slope * x

    sse = float(np.sum((y - y_hat) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    ssr = sst - sse
    mse = sse / (n - 2)
    f_stat = ssr / mse
    p_f = float(stats.f.sf(f_stat, 1, n - 2))

    return {
        "n": n,
        "slope": res.slope,
        "intercept": res.intercept,
        "r2": res.rvalue ** 2,
        "r": res.rvalue,
        "p_value": res.pvalue,
        "rmse": float(np.sqrt(sse / n)),
        "s": float(np.sqrt(mse)),
        "x_mean": float(x.mean()),
        "sxx": float(np.sum((x - x.mean()) ** 2)),
        "anova": pd.DataFrame(
            {
                "Sumber": ["Regresi", "Galat (Residual)", "Total"],
                "SS": [ssr, sse, sst],
                "df": [1, n - 2, n - 1],
                "MS": [ssr, mse, np.nan],
                "F": [f_stat, np.nan, np.nan],
                "p-value": [p_f, np.nan, np.nan],
            }
        ),
        "residual": y - y_hat,
        "y_hat": y_hat,
    }


def predict(model: dict, x0, alpha: float = 0.05):
    """Prediksi glukosa + prediction interval 95%."""
    x0 = np.asarray(x0, dtype=float)
    y0 = model["intercept"] + model["slope"] * x0
    t = stats.t.ppf(1 - alpha / 2, model["n"] - 2)
    se_pred = model["s"] * np.sqrt(
        1 + 1 / model["n"] + (x0 - model["x_mean"]) ** 2 / model["sxx"]
    )
    return y0, y0 - t * se_pred, y0 + t * se_pred


def classify(glucose: float) -> str:
    """Klasifikasi berdasarkan ambang glukosa puasa (acuan ADA)."""
    if glucose < 70:
        return "Hipoglikemia (Rendah)"
    if glucose < 100:
        return "Normal"
    if glucose < 126:
        return "Prediabetes"
    return "Tinggi (Diabetes)"


def kpi(css_class: str, label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="kpi {css_class}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>'
    )


# ------------------------------------------------------------------
# SIDEBAR - DATA KALIBRASI
# ------------------------------------------------------------------
st.sidebar.markdown("## ⚙️ Data Kalibrasi")
uploaded = st.sidebar.file_uploader(
    "Upload CSV sendiri (opsional)",
    type="csv",
    help=f"File harus punya kolom '{COL_X}' dan '{COL_Y}'.",
)

df = load_default_data()
if uploaded is not None:
    try:
        df_up = pd.read_csv(uploaded)
        if {COL_X, COL_Y}.issubset(df_up.columns):
            df = df_up
            st.sidebar.success("Data upload dipakai.")
        else:
            st.sidebar.error("Kolom tidak sesuai. Memakai data bawaan.")
    except Exception:
        st.sidebar.error("File tidak bisa dibaca. Memakai data bawaan.")
else:
    st.sidebar.info("Memakai dataset bawaan (21 titik, triplicate).")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Panduan status**\n\n"
    "🔴 < 70 : Hipoglikemia\n\n"
    "🟢 70 - 99 : Normal\n\n"
    "🟠 100 - 125 : Prediabetes\n\n"
    "🔴 ≥ 126 : Tinggi (Diabetes)"
)

x = df[COL_X].to_numpy(dtype=float)
y = df[COL_Y].to_numpy(dtype=float)
model = fit_model(x, y)

# ------------------------------------------------------------------
# HEADER
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🩸 GlucoCalib</h1>
        <p>Glucose Sensor Calibration Tool: prediksi kadar glukosa darah
        dari tegangan keluaran sensor (mV).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
c1.markdown(kpi("k1", "R² (akurasi model)", f"{model['r2']:.4f}",
                "makin dekat 1 makin akurat"), unsafe_allow_html=True)
c2.markdown(kpi("k2", "RMSE", f"{model['rmse']:.2f}", "mg/dL"),
            unsafe_allow_html=True)
c3.markdown(kpi("k3", "Sensitivitas (slope)", f"{model['slope']:.3f}",
                "mg/dL per mV"), unsafe_allow_html=True)
c4.markdown(kpi("k4", "Jumlah data", f"{model['n']}", "titik kalibrasi"),
            unsafe_allow_html=True)

sign = "+" if model["intercept"] >= 0 else "-"
st.markdown(
    f'<div class="formula">Persamaan kalibrasi: <b>Glukosa = '
    f'{model["slope"]:.4f} × Tegangan {sign} {abs(model["intercept"]):.2f}</b></div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# TAB
# ------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["🔬 Prediksi", "📊 Statistik Model", "📁 Data"])

# ---------------------------- TAB 1: PREDIKSI ----------------------
with tab1:
    col_in, col_plot = st.columns([1, 2])
    result = None

    with col_in:
        st.subheader("Masukkan Tegangan Sensor")
        with st.form("form_prediksi"):
            v_in = st.number_input(
                "Tegangan (mV)", min_value=0.0, max_value=2000.0,
                value=450.0, step=1.0,
            )
            submitted = st.form_submit_button("🔍 Prediksi")

        if submitted:
            y0, lo, hi = predict(model, v_in)
            y0, lo, hi = float(y0), float(lo), float(hi)
            result = (v_in, y0)

            label = classify(y0)
            color, bg, icon = STATUS_STYLE[label]
            st.markdown(
                f"""
                <div class="result" style="background:{bg}; border-color:{color};">
                    <div style="color:{INK};">Prediksi kadar glukosa</div>
                    <div class="big" style="color:{color};">{y0:.1f}
                        <span class="unit">mg/dL</span></div>
                    <div class="badge" style="background:{color};">{icon} {label}</div>
                    <div class="range">Rentang prediksi 95%:
                        <b>{lo:.1f} - {hi:.1f}</b> mg/dL</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if v_in < x.min() or v_in > x.max():
                st.warning(
                    f"⚠️ Input di luar rentang kalibrasi "
                    f"({x.min():.0f}-{x.max():.0f} mV). "
                    "Hasil adalah ekstrapolasi dan kurang andal."
                )
            if y0 < 0:
                st.error("Hasil negatif: tegangan tidak valid untuk sensor ini.")
        else:
            st.markdown(
                '<div class="idle">Isi tegangan, lalu klik <b>Prediksi</b>.</div>',
                unsafe_allow_html=True,
            )

    with col_plot:
        xs = np.linspace(x.min() - 20, x.max() + 20, 200)
        ys, lo_b, hi_b = predict(model, xs)
        y_top = float(max(y.max(), hi_b.max())) + 20

        fig = go.Figure()

        # Zona klinis berwarna
        zones = [
            (0, 70, "rgba(229,72,77,0.12)", "Rendah"),
            (70, 100, "rgba(46,158,91,0.14)", "Normal"),
            (100, 126, "rgba(245,166,35,0.16)", "Prediabetes"),
            (126, y_top, "rgba(198,40,40,0.10)", "Diabetes"),
        ]
        for y0_z, y1_z, fill, name in zones:
            fig.add_hrect(
                y0=y0_z, y1=y1_z, fillcolor=fill, line_width=0,
                annotation_text=name, annotation_position="top left",
                annotation_font=dict(size=11, color="#455A64"),
            )

        fig.add_trace(go.Scatter(
            x=np.concatenate([xs, xs[::-1]]),
            y=np.concatenate([hi_b, lo_b[::-1]]),
            fill="toself", fillcolor="rgba(30,136,229,0.18)",
            line=dict(width=0), name="Prediction interval 95%",
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", name="Garis regresi",
            line=dict(color=BLUE, width=4),
        ))
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="markers", name="Data kalibrasi",
            marker=dict(
                color=y, colorscale="Tealgrn", size=11,
                line=dict(color="white", width=1.5),
            ),
        ))
        if result:
            fig.add_trace(go.Scatter(
                x=[result[0]], y=[result[1]], mode="markers+text",
                name="Titik Anda", text=[f"{result[1]:.1f}"],
                textposition="top center",
                textfont=dict(size=14, color=RED),
                marker=dict(color=RED, size=22, symbol="star",
                            line=dict(color="white", width=2)),
            ))

        fig.update_layout(
            title=dict(text="Kurva Kalibrasi Sensor Glukosa",
                       font=dict(size=18, color=NAVY)),
            xaxis_title=COL_X, yaxis_title=COL_Y,
            yaxis=dict(range=[0, y_top]),
            height=500, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.2),
            margin=dict(l=10, r=10, t=50, b=10),
        )
        fig.update_xaxes(gridcolor="#E8EEF2")
        fig.update_yaxes(gridcolor="#E8EEF2")
        st.plotly_chart(fig, width="stretch")

# ---------------------------- TAB 2: STATISTIK ---------------------
with tab2:
    st.subheader("Ringkasan Regresi")
    summary = pd.DataFrame({
        "Parameter": ["Intercept (b0)", "Slope (b1)", "R", "R²",
                      "Std. error estimasi (s)", "RMSE", "p-value slope"],
        "Nilai": [model["intercept"], model["slope"], model["r"], model["r2"],
                  model["s"], model["rmse"], model["p_value"]],
    })
    st.dataframe(summary, hide_index=True, width="stretch")

    st.subheader("Tabel ANOVA Regresi")
    st.dataframe(model["anova"], hide_index=True, width="stretch")
    st.caption("H0: slope = 0 (tegangan tidak berpengaruh pada glukosa). "
               "p-value kecil → H0 ditolak, model signifikan.")

    st.subheader("Plot Residual")
    fig_r = go.Figure(go.Scatter(
        x=model["y_hat"], y=model["residual"], mode="markers",
        marker=dict(size=11, color=model["residual"], colorscale="RdYlGn_r",
                    line=dict(color="white", width=1), showscale=True,
                    colorbar=dict(title="Residual")),
    ))
    fig_r.add_hline(y=0, line_dash="dash", line_color=NAVY)
    fig_r.update_layout(
        xaxis_title="Glukosa terprediksi (mg/dL)",
        yaxis_title="Residual (mg/dL)", height=360,
        plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
    )
    fig_r.update_xaxes(gridcolor="#E8EEF2")
    fig_r.update_yaxes(gridcolor="#E8EEF2")
    st.plotly_chart(fig_r, width="stretch")
    st.caption("Residual yang tersebar acak di sekitar 0 menandakan asumsi "
               "linearitas terpenuhi.")

# ---------------------------- TAB 3: DATA --------------------------
with tab3:
    st.subheader("Dataset Kalibrasi")
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption(
        "Data kalibrasi simulasi (7 konsentrasi × 3 ulangan), dirancang "
        "mengacu pada karakteristik sensor pada MDPI Sensors 2023, 23(9), 4541 "
        "dan PMC7253623 (2020)."
    )

st.divider()
st.caption("⚠️ Tool ini untuk keperluan edukasi/akademik, bukan alat diagnosis medis.")

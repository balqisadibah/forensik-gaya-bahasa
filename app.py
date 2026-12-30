"""Fundamental Sains Data - dashboard authorship attribution The Federalist Papers.

Jalankan:  streamlit run app.py   (fedPapers85.csv satu folder dengan app.py)
"""

import base64
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# scikit-learn >= 1.9 memberi peringatan untuk SVC(probability=True); fungsinya tetap jalan
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

# ============================================================
# KONFIGURASI & WARNA
# ============================================================
st.set_page_config(
    page_title="Forensik Gaya Bahasa | Fundamental Sains Data",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_PATH = Path(__file__).parent / "fedPapers85.csv"
LABELS = ["Hamilton", "Madison"]
DISPUTED = "Sengketa"

# Palet Baker Street
PARCHMENT, PARCHMENT_DARK, CARD = "#F6F1E7", "#EFE7D6", "#FBF7EE"
MAHOGANY, INK, CRIMSON, GOLD = "#2C1E16", "#1A1412", "#8B1E1E", "#B48A3E"
COLORS = {"Hamilton": "#1E3A5F", "Madison": "#9A3412", DISPUTED: "#15803D"}
PLOT_CONFIG = {"displayModeBar": False}

SERIF = "'Playfair Display', Georgia, 'Times New Roman', serif"
BODY = "'Merriweather', Georgia, serif"
TYPEWRITER = "'Courier Prime', 'IBM Plex Mono', 'Courier New', monospace"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Courier+Prime:wght@400;700&family=Merriweather:wght@400;700&family=Playfair+Display:wght@700;800&display=swap');

.stApp {
  background-color: #F6F1E7;
  background-image:
    radial-gradient(ellipse at center, transparent 60%, rgba(91, 62, 30, 0.13) 100%),
    repeating-linear-gradient(0deg, rgba(91, 62, 30, 0.028) 0 1px, transparent 1px 4px);
  color: #1A1412;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.4rem; padding-bottom: 1rem; max-width: 1400px; }

/* HERO */
.hero { display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  background: linear-gradient(100deg, #1d130e, #2C1E16 55%, #45301f);
  border: 6px double #B48A3E; border-radius: 6px; padding: 0.4rem 1.4rem;
  margin-bottom: 0.6rem; box-shadow: 0 8px 20px rgba(44, 30, 22, 0.28); }
.hero .file { font-family: __TYPE__; color: #E5C579; font-size: 0.82rem;
  font-weight: 700; letter-spacing: 3px; }
.hero .title { font-family: __SERIF__; color: #FBF7EE; font-size: 1.85rem;
  font-weight: 800; line-height: 1.2; }
.hero .sub { font-family: __BODY__; color: #EFE7D6; font-size: 0.88rem; }
.hero img { height: 90px; flex: none; }

/* CUE CARD: catatan detektif */
.cue { display: flex; gap: 0.9rem; align-items: center; background: #EFE7D6;
  border: 1px solid #B48A3E; border-left: 8px solid #8B1E1E; border-radius: 4px;
  padding: 0.5rem 1rem; margin: 0.2rem 0 0.7rem 0; color: #1A1412;
  font-family: __BODY__; font-size: 1rem; box-shadow: 2px 3px 0 rgba(44, 30, 22, 0.12); }
.cue .time { font-family: __TYPE__; font-weight: 700; white-space: nowrap; color: #8B1E1E;
  border: 2px solid #8B1E1E; padding: 0.1rem 0.6rem; transform: rotate(-2deg); }
.cue .text { flex: 1; }
.cue img { height: 62px; flex: none; margin: -6px 0; }

/* EVIDENCE CARDS */
.cards { display: flex; gap: 0.7rem; margin-bottom: 0.7rem; flex-wrap: wrap; }
.card { flex: 1; min-width: 150px; background: #FBF7EE; border: 4px double #2C1E16;
  border-radius: 3px; padding: 0.35rem 0.8rem 0.45rem; text-align: center;
  box-shadow: 3px 4px 0 rgba(44, 30, 22, 0.14); }
.card .label { font-family: __TYPE__; font-size: 0.8rem; font-weight: 700; color: #1A1412;
  text-transform: uppercase; border-bottom: 2px solid var(--accent); padding-bottom: 2px; }
.card .value { font-family: __SERIF__; font-size: 1.85rem; font-weight: 800;
  color: var(--accent); line-height: 1.25; }
.card .note { font-family: __TYPE__; font-size: 0.8rem; color: #3d2f26; }

/* VERDICT & SEGEL */
.verdict { border: 5px double #EFE7D6; outline: 2px solid var(--v); background: var(--v);
  border-radius: 3px; padding: 0.6rem 1rem; color: #FBF7EE; font-family: __BODY__; }
.verdict b { font-family: __SERIF__; font-size: 1.2rem; }
.sealrow { display: flex; align-items: center; justify-content: center; gap: 1.2rem; }
.sealrow img { height: 68px; }

/* TAB: map arsip */
.stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"] { gap: 6px;
  border-bottom: 4px solid #2C1E16; }
.stTabs [data-baseweb="tab"], .stTabs [data-testid="stTab"] { height: 44px;
  padding: 0 12px; background: #EFE7D6; border: 1px solid #B48A3E; border-bottom: none;
  border-radius: 10px 10px 0 0; }
.stTabs [data-baseweb="tab"] p, .stTabs [data-testid="stTab"] p {
  font-family: __TYPE__; font-size: 0.94rem; font-weight: 700; color: #1A1412; }
.stTabs [aria-selected="true"] { background: #2C1E16 !important; }
.stTabs [aria-selected="true"] p { color: #F3DFAE !important; }
.stTabs [data-baseweb="tab-highlight"] { background: #8B1E1E; }

/* BINGKAI GRAFIK & WIDGET */
[data-testid="stPlotlyChart"] { background: #FBF7EE; border-radius: 2px;
  box-shadow: 0 0 0 1px #B48A3E, 0 0 0 3px #FBF7EE, 0 0 0 4px #B48A3E; }
[data-testid="stWidgetLabel"] p { font-family: __TYPE__; font-weight: 700; color: #1A1412; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { opacity: 1 !important; }
[data-testid="stCaptionContainer"] p { color: #3d2f26; font-family: __TYPE__; }
.stTextArea textarea { font-family: __TYPE__; font-size: 0.98rem; background: #FBF7EE;
  color: #1A1412; }
.stButton button { border: 3px double #F3DFAE; border-radius: 3px; }
.stButton button p { font-family: __TYPE__; font-weight: 700; letter-spacing: 1px; }
[data-testid="stExpander"] { background: #FBF7EE; }
</style>
"""
st.markdown(
    CSS.replace("__SERIF__", SERIF).replace("__BODY__", BODY).replace("__TYPE__", TYPEWRITER),
    unsafe_allow_html=True,
)


# ============================================================
# ILUSTRASI SVG (tertanam di kode, tanpa file atau link gambar)
# ============================================================
def svg_img(svg, alt):
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img alt="{alt}" src="data:image/svg+xml;base64,{data}">'


MANUSCRIPT_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 240">
  <circle cx="145" cy="120" r="112" fill="#B48A3E" opacity="0.25"/>
  <circle cx="145" cy="120" r="112" fill="none" stroke="#E5C579" stroke-width="3"/>
  <!-- naskah -->
  <g transform="rotate(-7 130 125)">
    <rect x="66" y="38" width="128" height="168" rx="4" fill="#F3E6C4"
          stroke="#B48A3E" stroke-width="4"/>
    <path d="M96 58 H164" stroke="#2C1E16" stroke-width="6" stroke-linecap="round"/>
    <path d="M82 80 H178 M82 96 H170 M82 112 H178 M82 128 H158
             M82 144 H176 M82 160 H166 M82 176 H134" stroke="#6b5240"
          stroke-width="4" stroke-linecap="round"/>
  </g>
  <!-- pena bulu -->
  <path d="M188 150 C190 98 220 48 278 14 C276 62 252 108 206 128 Z"
        fill="#FBF7EE" stroke="#B48A3E" stroke-width="3"/>
  <path d="M170 196 C192 138 224 82 272 22" fill="none" stroke="#8B1E1E"
        stroke-width="4" stroke-linecap="round"/>
  <path d="M208 108 L231 101 M222 85 L247 76 M239 62 L261 51" stroke="#B48A3E"
        stroke-width="2" stroke-linecap="round"/>
  <!-- kaca pembesar -->
  <circle cx="112" cy="150" r="39" fill="#FBF7EE" fill-opacity="0.25"
          stroke="#E5C579" stroke-width="9"/>
  <path d="M84 179 L48 217" stroke="#E5C579" stroke-width="14" stroke-linecap="round"/>
  <path d="M90 136 C96 123 111 118 123 123" fill="none" stroke="#FFFFFF"
        stroke-width="4" stroke-linecap="round"/>
</svg>
"""


def stamp_svg(title, subtitle, color):
    size = 30 if len(title) <= 11 else 24
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 270 110">
  <g transform="rotate(-6 135 55)" fill="none" stroke="{color}">
    <rect x="12" y="18" width="246" height="74" rx="8" stroke-width="5"/>
    <rect x="19" y="25" width="232" height="60" rx="4" stroke-width="1.5"/>
    <g fill="{color}" stroke="none" text-anchor="middle" font-weight="bold"
       font-family="Courier Prime, Courier New, monospace">
      <text x="135" y="58" font-size="{size}">{title}</text>
      <text x="135" y="78" font-size="13">{subtitle}</text>
    </g>
  </g>
</svg>
"""


def seal_svg(letter):
    bumps = "".join(
        f'<circle cx="{60 + 44 * np.cos(a):.1f}" cy="{60 + 44 * np.sin(a):.1f}" r="11"/>'
        for a in np.linspace(0, 2 * np.pi, 18, endpoint=False)
    )
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <g fill="#8B1E1E">{bumps}<circle cx="60" cy="60" r="46"/></g>
  <circle cx="60" cy="60" r="35" fill="#7a1818" stroke="#c4544a" stroke-width="3"/>
  <text x="60" y="77" text-anchor="middle" font-size="50" font-weight="bold"
        font-family="Georgia, serif" fill="#F0C9B8">{letter}</text>
</svg>
"""


# ============================================================
# KOMPONEN UI
# ============================================================
def cue(time_label, text, extra=""):
    st.markdown(
        f'<div class="cue"><span class="time">{time_label}</span>'
        f'<span class="text">{text}</span>{extra}</div>',
        unsafe_allow_html=True,
    )


def cards(items):
    """items: daftar tuple (label, nilai, catatan, warna)."""
    html = "".join(
        f'<div class="card" style="--accent:{color}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="note">{note}</div></div>'
        for label, value, note, color in items
    )
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def style_fig(fig, height, title):
    fig.update_layout(
        height=height,
        title=dict(text=title, x=0.02, font=dict(family=SERIF, size=18, color=INK)),
        margin=dict(t=75, b=50, l=65, r=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=TYPEWRITER, color=INK, size=13),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""),
        hoverlabel=dict(bgcolor=CARD, font=dict(family=TYPEWRITER, color=INK)),
    )
    grid = "rgba(44,30,22,0.14)"
    fig.update_xaxes(automargin=True, gridcolor=grid, zerolinecolor=GOLD)
    fig.update_yaxes(automargin=True, gridcolor=grid, zerolinecolor=GOLD)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOT_CONFIG)


# ============================================================
# DATA & MODEL
# ============================================================
def build_model(name):
    """Pipeline: scaler hanya belajar dari data latih pada tiap fold (tanpa kebocoran)."""
    if name == "Naive Bayes":
        return make_pipeline(GaussianNB())
    return make_pipeline(
        StandardScaler(), SVC(kernel="linear", probability=True, random_state=42)
    )


@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c not in ["author", "filename"]]
    return df, feature_cols


@st.cache_resource
def train_models(df, feature_cols):
    known = df[df["author"].isin(LABELS)].reset_index(drop=True)
    disputed = df[df["author"] == "dispt"].reset_index(drop=True)
    X, y = known[feature_cols], known["author"]
    X_disp = disputed[feature_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = {}
    for name in ["Naive Bayes", "SVM Linear"]:
        cv_scores = cross_val_score(build_model(name), X, y, cv=cv, scoring="f1_macro")
        y_pred = build_model(name).fit(X_train, y_train).predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="weighted", zero_division=0
        )
        per_class = precision_recall_fscore_support(
            y_test, y_pred, labels=LABELS, zero_division=0
        )
        macro_f1 = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )[2]
        results[name] = {
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "macro_f1": macro_f1,
            "per_class": per_class,
            "cm": confusion_matrix(y_test, y_pred, labels=LABELS),
        }

    # Model terbaik dipilih dari CV (bukan dari data uji). Jika seri, pilih SVM.
    best = max(["SVM Linear", "Naive Bayes"], key=lambda n: results[n]["cv_mean"])

    # Model akhir dilatih ulang memakai seluruh 66 esai berlabel
    final_models = {name: build_model(name).fit(X, y) for name in results}

    # PCA dipasang pada data berlabel; esai sengketa hanya diproyeksikan
    scaler = StandardScaler().fit(X)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaler.transform(X))
    coords_disp = pca.transform(scaler.transform(X_disp))
    pca_df = pd.concat(
        [
            pd.DataFrame(
                {"PC1": coords[:, 0], "PC2": coords[:, 1],
                 "Kategori": y, "Dokumen": known["filename"]}
            ),
            pd.DataFrame(
                {"PC1": coords_disp[:, 0], "PC2": coords_disp[:, 1],
                 "Kategori": DISPUTED, "Dokumen": disputed["filename"]}
            ),
        ],
        ignore_index=True,
    )

    return {
        "known": known,
        "disputed": disputed,
        "results": results,
        "best": best,
        "final": final_models,
        "pca_df": pca_df,
        "explained": pca.explained_variance_ratio_,
        "n_test": len(y_test),
        "test_counts": y_test.value_counts().to_dict(),
    }


def pct(p):
    """Persentase untuk ditampilkan: tidak pernah menulis 0% atau 100% mutlak."""
    if p > 0.99:
        return ">99%"
    if p < 0.01:
        return "<1%"
    return f"{p:.1%}"


def predict_table(model, X):
    """Label prediksi + probabilitas dengan urutan kolom [Hamilton, Madison]."""
    classes = list(model.classes_)
    probs = model.predict_proba(X)[:, [classes.index(label) for label in LABELS]]
    return model.predict(X), probs


def detect_scale(known, feature_cols):
    """Tebak satuan frekuensi di CSV (per 1, 10, 100, atau 1000 kata).

    Asumsi: 70 kata tugas mencakup kira-kira separuh dari seluruh kata dalam teks.
    """
    median_sum = float(known[feature_cols].sum(axis=1).median())
    ratio = max(median_sum, 1e-9) / 0.5
    power = 10 ** int(round(np.log10(ratio)))
    return power if 0.75 <= ratio / power <= 1.25 else ratio


if not DATA_PATH.exists():
    st.error("File **fedPapers85.csv** tidak ditemukan. Letakkan satu folder dengan app.py.")
    st.stop()

df, feature_cols = load_data(str(DATA_PATH))
M = train_models(df, feature_cols)
known, disputed, results, best = M["known"], M["disputed"], M["results"], M["best"]
best_res = results[best]
best_model = M["final"][best]
other = "Naive Bayes" if best == "SVM Linear" else "SVM Linear"

n_ham = int((known["author"] == "Hamilton").sum())
n_mad = int((known["author"] == "Madison").sum())
n_disp = len(disputed)
baseline = max(n_ham, n_mad) / len(known)

# Prediksi esai sengketa
disp_pred, disp_prob = predict_table(best_model, disputed[feature_cols])
other_pred = M["final"][other].predict(disputed[feature_cols])
res_disputed = pd.DataFrame(
    {
        "Dokumen": disputed["filename"],
        "Prediksi": disp_pred,
        "Hamilton (%)": disp_prob[:, 0] * 100,
        "Madison (%)": disp_prob[:, 1] * 100,
        "Keyakinan (%)": [
            disp_prob[i, LABELS.index(label)] * 100 for i, label in enumerate(disp_pred)
        ],
        f"Cek silang {other}": other_pred,
    }
)
disp_mad = int((disp_pred == "Madison").sum())
disp_ham = int((disp_pred == "Hamilton").sum())

# ============================================================
# HEADER & TAB
# ============================================================
st.markdown(
    '<div class="hero"><div>'
    '<div class="file">FUNDAMENTAL SAINS DATA • FORENSIC STYLOMETRY</div>'
    '<div class="title">Forensik Gaya Bahasa (Authorship Attribution)</div>'
    '<div class="sub">Klasifikasi Penulis Dokumen Anonim The Federalist Papers '
    'Berbasis Frekuensi Function Words</div></div>'
    f'{svg_img(MANUSCRIPT_SVG, "Naskah kuno dengan pena bulu dan kaca pembesar")}'
    "</div>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Misteri & Sidik Jari Kata",
        "2. Adu Algoritma & Evaluasi",
        "3. Investigasi Esai Sengketa",
        "4. Simulasi Uji Teks Live",
    ]
)

# ==================== TAB 1 ====================
with tab1:
    cue(
        "0:00–1:30",
        f"<b>{n_disp} esai tanpa pemilik pasti.</b> Kita lacak penulisnya bukan dari topik, "
        "tetapi dari kebiasaan memakai kata kecil seperti <i>upon, by, there</i>.",
    )
    cards(
        [
            ("Total Korpus", len(df), "total berkas esai", MAHOGANY),
            ("Kelas A: Hamilton", n_ham, "esai berlabel", COLORS["Hamilton"]),
            ("Kelas B: Madison", n_mad, "esai berlabel", COLORS["Madison"]),
            ("Data Sengketa", n_disp, "esai sengketa", COLORS[DISPUTED]),
            ("Ekstraksi Fitur", len(feature_cols), "kata tugas", CRIMSON),
        ]
    )

    left, right = st.columns(2)
    with left:
        default_words = [
            w for w in ["to", "of", "the", "and", "would", "by", "upon", "there"]
            if w in feature_cols
        ]
        words_selected = st.multiselect(
            "Pilih kata untuk dibandingkan", options=feature_cols, default=default_words
        )
        relative = st.toggle(
            "Perbesar perbedaan (skala relatif)",
            help="Selisih rata-rata Hamilton dan Madison dibagi simpangan baku kata tersebut.",
        )
        if words_selected:
            means = known.groupby("author")[words_selected].mean().reindex(LABELS)
            if relative:
                std = known[words_selected].std().replace(0, np.nan)
                diff = ((means.loc["Hamilton"] - means.loc["Madison"]) / std).fillna(0)
                diff = diff.sort_values()
                fig = go.Figure(
                    go.Bar(
                        x=diff.values,
                        y=diff.index,
                        orientation="h",
                        marker_color=[
                            COLORS["Hamilton"] if v > 0 else COLORS["Madison"] for v in diff
                        ],
                        hovertemplate="%{y}: %{x:.2f}<extra></extra>",
                    )
                )
                fig.update_xaxes(title="◀ lebih Madison  |  lebih Hamilton ▶")
                show(style_fig(fig, 390, "Kata mana yang membedakan?"))
            else:
                long_df = means.T.rename_axis("Kata").reset_index().melt(
                    id_vars="Kata", var_name="Penulis", value_name="Frekuensi"
                )
                fig = px.bar(
                    long_df, x="Kata", y="Frekuensi", color="Penulis",
                    barmode="group", color_discrete_map=COLORS,
                )
                fig.update_xaxes(title="")
                show(style_fig(fig, 390, "Rata-rata frekuensi kata"))
        else:
            st.info("Pilih minimal satu kata.")

    with right:
        fig = px.scatter(
            M["pca_df"], x="PC1", y="PC2", color="Kategori", symbol="Kategori",
            hover_name="Dokumen", color_discrete_map=COLORS,
            symbol_map={"Hamilton": "circle", "Madison": "square", DISPUTED: "diamond"},
        )
        fig.update_traces(marker=dict(size=11, opacity=0.85, line=dict(width=1, color=CARD)))
        fig.update_traces(marker=dict(size=16, line=dict(width=2, color=INK)),
                          selector=dict(name=DISPUTED))
        fig.update_xaxes(title=f"PC1 ({M['explained'][0]:.0%} variasi)")
        fig.update_yaxes(title=f"PC2 ({M['explained'][1]:.0%} variasi)")
        show(style_fig(fig, 505, "Peta gaya penulisan (PCA 2D)"))
        st.caption("PCA hanya ringkasan visual 2 dimensi. Model memakai semua fitur.")

# ==================== TAB 2 ====================
with tab2:
    cue(
        "1:30–3:00",
        "<b>Dua detektif diadu:</b> Naive Bayes vs SVM Linear, lewat 5-Fold CV dan uji 80:20. "
        f"Pemenang berdasarkan CV: <b>{best}</b>.",
    )
    cards(
        [
            ("Accuracy", f"{best_res['accuracy']:.1%}", f"{best}, data uji", MAHOGANY),
            ("Precision", f"{best_res['precision']:.1%}", "rata-rata tertimbang", MAHOGANY),
            ("Recall", f"{best_res['recall']:.1%}", "rata-rata tertimbang", MAHOGANY),
            ("F1-Score", f"{best_res['f1']:.1%}", f"macro F1: {best_res['macro_f1']:.1%}", MAHOGANY),
            ("CV macro F1", f"{best_res['cv_mean']:.1%}",
             f"5 fold, ± {best_res['cv_std']:.1%}", CRIMSON),
        ]
    )

    c1, c2, c3 = st.columns([1.15, 1, 1])
    with c1:
        comp = pd.DataFrame(
            [
                {"Algoritma": name, "Metrik": metric, "Skor": res[key] * 100}
                for name, res in results.items()
                for metric, key in [("CV macro F1", "cv_mean"), ("Test Accuracy", "accuracy")]
            ]
        )
        fig = px.bar(
            comp, x="Algoritma", y="Skor", color="Metrik", barmode="group",
            text="Skor", color_discrete_sequence=[GOLD, MAHOGANY],
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.add_hline(y=baseline * 100, line_dash="dash", line_color=CRIMSON)
        fig.update_yaxes(range=[0, 115], title="%")
        fig.update_xaxes(title="")
        show(style_fig(fig, 340, "Adu performa"))
        st.caption(f"Garis crimson: akurasi jika selalu menebak Hamilton ({baseline:.1%}).")

    with c2:
        cm = best_res["cm"]
        fig = go.Figure(
            go.Heatmap(
                z=cm, x=LABELS, y=LABELS, text=cm, texttemplate="<b>%{text}</b>",
                textfont=dict(size=28), colorscale=[[0, PARCHMENT_DARK], [1, MAHOGANY]],
                showscale=False, xgap=4, ygap=4,
                hovertemplate="Asli %{y}, ditebak %{x}: %{z}<extra></extra>",
            )
        )
        fig.update_xaxes(title="Tebakan model")
        fig.update_yaxes(title="Penulis asli", autorange="reversed")
        show(style_fig(fig, 340, "Confusion Matrix"))
        counts = M["test_counts"]
        st.caption(
            f"Data uji: {M['n_test']} esai "
            f"({counts.get('Hamilton', 0)} Hamilton, {counts.get('Madison', 0)} Madison)."
        )

    with c3:
        precision, recall, f1, _ = best_res["per_class"]
        per_class = pd.DataFrame(
            [
                {"Penulis": label, "Metrik": metric, "Skor": values[i] * 100}
                for i, label in enumerate(LABELS)
                for metric, values in [("Precision", precision), ("Recall", recall), ("F1", f1)]
            ]
        )
        fig = px.bar(
            per_class, x="Metrik", y="Skor", color="Penulis", barmode="group",
            text="Skor", color_discrete_map=COLORS,
        )
        fig.update_traces(texttemplate="%{text:.0f}", textposition="outside")
        fig.update_yaxes(range=[0, 115], title="%")
        fig.update_xaxes(title="")
        show(style_fig(fig, 340, "Skor per penulis"))

    errors = int(best_res["cm"].sum() - np.trace(best_res["cm"]))
    good = (
        best_res["cv_mean"] >= 0.90
        and best_res["macro_f1"] >= 0.85
        and best_res["accuracy"] > baseline
    )
    color = COLORS[DISPUTED] if good else CRIMSON
    headline = (
        "✅ Is it good enough? YA, sebagai alat penyaring awal."
        if good
        else "⚠️ Is it good enough? BELUM meyakinkan."
    )
    st.markdown(
        f'<div class="verdict" style="--v:{color}"><b>{headline}</b><br>'
        f"Salah tebak {errors} dari {M['n_test']} esai uji. Data uji kecil (1 esai = "
        f"{1 / M['n_test']:.1%} akurasi), jadi bukan bukti hukum yang berdiri sendiri.</div>",
        unsafe_allow_html=True,
    )

# ==================== TAB 3 ====================
with tab3:
    if disp_ham == 0:
        story = (
            f"<b>Vonis model: seluruh {n_disp} esai mirip Madison</b>, searah dengan "
            "studi klasik Mosteller &amp; Wallace."
        )
    else:
        story = (
            f"<b>Vonis model: {disp_mad} mirip Madison, {disp_ham} mirip Hamilton.</b> "
            "Studi klasik Mosteller &amp; Wallace condong ke Madison untuk semua esai sengketa, "
            "jadi hasil Hamilton perlu dibahas sebagai perbedaan."
        )
    if disp_ham == 0:
        stamp = stamp_svg("TERIDENTIFIKASI", f"{disp_mad}/{n_disp} MADISON", CRIMSON)
    else:
        stamp = stamp_svg("PERLU DITINJAU", f"{disp_mad} MADISON / {disp_ham} HAMILTON", CRIMSON)
    seal = svg_img(seal_svg("M" if disp_mad >= disp_ham else "H"), "Segel lilin")
    cue("3:00–4:00", story, svg_img(stamp, "Stempel hasil investigasi") + seal)

    agree = int((disp_pred == other_pred).sum())
    cards(
        [
            ("Mirip Madison", disp_mad, f"dari {n_disp} esai", COLORS["Madison"]),
            ("Mirip Hamilton", disp_ham, f"dari {n_disp} esai", COLORS["Hamilton"]),
            ("Rata-rata keyakinan", f"{res_disputed['Keyakinan (%)'].mean():.1f}%",
             f"model {best}", MAHOGANY),
            ("Dua model sepakat", f"{agree}/{n_disp}", f"cek silang {other}", CRIMSON),
        ]
    )

    left, right = st.columns([1.8, 1])
    with left:
        bars = res_disputed.melt(
            id_vars="Dokumen", value_vars=["Hamilton (%)", "Madison (%)"],
            var_name="Penulis", value_name="Probabilitas",
        )
        bars["Penulis"] = bars["Penulis"].str.replace(" (%)", "", regex=False)
        fig = px.bar(
            bars, x="Probabilitas", y="Dokumen", color="Penulis", orientation="h",
            color_discrete_map=COLORS,
        )
        fig.add_vline(x=50, line_dash="dot", line_color=INK)
        fig.update_xaxes(title="Probabilitas (%)", range=[0, 100])
        fig.update_yaxes(title="", autorange="reversed", dtick=1)
        show(style_fig(fig, 430, "Probabilitas tiap esai"))

    with right:
        fig = go.Figure(
            go.Pie(
                labels=LABELS, values=[disp_ham, disp_mad], hole=0.62, sort=False,
                marker=dict(colors=[COLORS[label] for label in LABELS],
                            line=dict(color=CARD, width=3)),
                text=[str(v) if v else "" for v in (disp_ham, disp_mad)],
                textinfo="text", textfont_size=20,
            )
        )
        fig.add_annotation(text=f"<b>{n_disp}</b><br>esai", showarrow=False, font_size=24)
        show(style_fig(fig, 430, "Hasil investigasi"))

    with st.expander("📋 Tabel bukti lengkap"):
        percent = st.column_config.NumberColumn(format="%.2f%%")
        st.dataframe(
            res_disputed,
            width="stretch",
            hide_index=True,
            column_config={
                "Hamilton (%)": percent,
                "Madison (%)": percent,
                "Keyakinan (%)": st.column_config.ProgressColumn(
                    format="%.2f%%", min_value=0, max_value=100
                ),
            },
        )

# ==================== TAB 4 ====================
# Kutipan The Federalist (1787, domain publik). Kedua esai ini termasuk data latih.
PRESETS = {
    "Contoh A: Federalist No. 1 (Hamilton)": (
        "After an unequivocal experience of the inefficacy of the subsisting federal "
        "government, you are called upon to deliberate on a new Constitution for the "
        "United States of America. The subject speaks its own importance; comprehending "
        "in its consequences nothing less than the existence of the UNION, the safety "
        "and welfare of the parts of which it is composed, the fate of an empire in many "
        "respects the most interesting in the world. It has been frequently remarked "
        "that it seems to have been reserved to the people of this country, by their "
        "conduct and example, to decide the important question, whether societies of men "
        "are really capable or not of establishing good government from reflection and "
        "choice, or whether they are forever destined to depend for their political "
        "constitutions on accident and force. If there be any truth in the remark, the "
        "crisis at which we are arrived may with propriety be regarded as the era in "
        "which that decision is to be made; and a wrong election of the part we shall "
        "act may, in this view, deserve to be considered as the general misfortune of "
        "mankind."
    ),
    "Contoh B: Federalist No. 10 (Madison)": (
        "There are two methods of curing the mischiefs of faction: the one, by removing "
        "its causes; the other, by controlling its effects. There are again two methods "
        "of removing the causes of faction: the one, by destroying the liberty which is "
        "essential to its existence; the other, by giving to every citizen the same "
        "opinions, the same passions, and the same interests. It could never be more "
        "truly said than of the first remedy, that it was worse than the disease. "
        "Liberty is to faction what air is to fire, an aliment without which it "
        "instantly expires. But it could not be less folly to abolish liberty, which is "
        "essential to political life, because it nourishes faction, than it would be to "
        "wish the annihilation of air, which is essential to animal life, because it "
        "imparts to fire its destructive agency. The second expedient is as "
        "impracticable as the first would be unwise. As long as the reason of man "
        "continues fallible, and he is at liberty to exercise it, different opinions "
        "will be formed. As long as the connection subsists between his reason and his "
        "self-love, his opinions and his passions will have a reciprocal influence on "
        "each other; and the former will be objects to which the latter will attach "
        "themselves."
    ),
    "Tulis / tempel teks sendiri": "",
}

with tab4:
    cue(
        "4:00–5:00",
        "<b>Uji langsung:</b> jarum menunjukkan teks lebih dekat ke siapa. "
        "Penutup: ini petunjuk forensik, keputusan akhir tetap perlu ahli.",
    )
    left, right = st.columns([1, 1.15])

    with left:
        preset = st.selectbox("Pilih contoh teks cepat", list(PRESETS))
        user_input = st.text_area(
            "Teks bahasa Inggris", value=PRESETS[preset], height=200, key=f"text_{preset}"
        )
        run = st.button("🔍 Pindai gaya bahasa", type="primary", width="stretch")

    with right:
        if run:
            st.session_state["scanned"] = user_input
        # Hasil tetap tampil, tetapi hilang jika teks sudah diganti
        if user_input.strip() and st.session_state.get("scanned") == user_input:
            tokens = re.findall(r"[a-z]+", user_input.lower())
            matched = sum(token in {f.lower() for f in feature_cols} for token in tokens)
            if matched == 0:
                st.warning("Tidak ada kata tugas yang dikenali. Gunakan teks bahasa Inggris.")
            else:
                scale = detect_scale(known, feature_cols)
                freqs = [tokens.count(f.lower()) / len(tokens) * scale for f in feature_cols]
                sample = pd.DataFrame([freqs], columns=feature_cols)
                # Uji live memakai SVM Linear: probabilitas Naive Bayes cenderung ekstrem
                _, prob = predict_table(M["final"]["SVM Linear"], sample)
                winner = int(np.argmax(prob[0]))
                label, confidence = LABELS[winner], prob[0, winner] * 100

                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=min(confidence, 99.0),
                        number=dict(prefix=">" if confidence > 99 else "", suffix="%",
                                    valueformat=".0f" if confidence > 99 else ".1f",
                                    font=dict(size=40)),
                        title=dict(text=f"Mirip Gaya <b>{label.upper()}</b> ({pct(confidence / 100)})",
                                   font=dict(family=SERIF, size=22, color=COLORS[label])),
                        gauge=dict(
                            axis=dict(range=[0, 100], tickvals=[0, 25, 50, 75, 100]),
                            bar=dict(color=COLORS[label], thickness=0.75),
                            bgcolor=PARCHMENT_DARK,
                            bordercolor=GOLD, borderwidth=2,
                        ),
                    )
                )
                fig.update_layout(height=220, margin=dict(t=70, b=10, l=60, r=60),
                                  paper_bgcolor="rgba(0,0,0,0)",
                                  font=dict(family=TYPEWRITER, color=INK))
                show(fig)
                status = "CONFIRMED" if len(tokens) >= 500 else "PREDIKSI MODEL"
                note = f"INDIKASI: {label.upper()}"
                st.markdown(
                    '<div class="sealrow">'
                    + svg_img(seal_svg(label[0]), f"Segel lilin {label}")
                    + svg_img(stamp_svg(status, note, CRIMSON), f"Stempel {status}")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"SVM Linear • Hamilton {pct(prob[0, 0])} • Madison {pct(prob[0, 1])} • "
                    f"{len(tokens)} kata, {matched} di antaranya kata tugas."
                )
                if len(tokens) < 500:
                    st.warning("Teks pendek: hasil hanya ilustrasi, angkanya mudah berubah.")

                # Kontribusi tiap kata pada SVM linear = bobot x nilai terstandar.
                # Positif mendorong ke Madison, negatif ke Hamilton.
                scaler, svm = [step for _, step in M["final"]["SVM Linear"].steps]
                contrib = pd.Series(
                    svm.coef_[0] * scaler.transform(sample)[0], index=feature_cols
                )
                key_words = contrib.abs().sort_values(ascending=False).head(8).index
                key = contrib[key_words]
                counts = [tokens.count(w.lower()) for w in key_words]
                fig = go.Figure(
                    go.Bar(
                        x=key.values,
                        y=[f"{w} ({n}×)" for w, n in zip(key_words, counts)],
                        orientation="h",
                        marker_color=[
                            COLORS["Madison"] if v > 0 else COLORS["Hamilton"] for v in key
                        ],
                        hovertemplate="%{y}: %{x:.2f}<extra></extra>",
                    )
                )
                limit = float(key.abs().max()) * 1.15 or 1.0
                fig.update_xaxes(range=[-limit, limit], title="◀ ke Hamilton  |  ke Madison ▶")
                fig.update_yaxes(autorange="reversed")
                style_fig(fig, 370, "Kata Paling Memengaruhi Keputusan:<br>Bobot SVM Linear")
                fig.update_layout(margin=dict(t=90), title_y=0.95, title_yanchor="top")
                show(fig)
                st.caption(
                    "Angka dalam kurung = jumlah kemunculan di teks. Kata yang tidak muncul (0×) "
                    "juga bisa berpengaruh. Hanya 8 dari seluruh kata tugas yang ditampilkan."
                )

                with st.expander("📊 Lihat perbandingan frekuensi kata"):
                    top = sample.iloc[0].sort_values(ascending=False).head(8).index.tolist()
                    means = known.groupby("author")[top].mean()
                    fig = go.Figure()
                    fig.add_bar(name="Teks Input", x=top, y=sample[top].iloc[0], marker_color=INK)
                    for name in LABELS:
                        fig.add_bar(name=name, x=top, y=means.loc[name], marker_color=COLORS[name])
                    fig.update_layout(barmode="group")
                    style_fig(fig, 290, "Perbandingan Frekuensi Kata Tugas:<br>"
                                        "Teks Input vs Rata-Rata Penulis")
                    fig.update_layout(height=310, margin=dict(t=110), title_y=0.94, title_yanchor="top")
                    show(fig)
        else:
            st.info("👈 Pilih contoh, lalu klik **Pindai gaya bahasa**.")

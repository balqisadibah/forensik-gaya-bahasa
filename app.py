"""Forensik Gaya Bahasa - dashboard authorship attribution The Federalist Papers.

Jalankan:  streamlit run app.py   (fedPapers85.csv satu folder dengan app.py)
"""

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
    page_title="Forensik Gaya Bahasa",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_PATH = Path(__file__).parent / "fedPapers85.csv"
LABELS = ["Hamilton", "Madison"]
DISPUTED = "Sengketa"
COLORS = {"Hamilton": "#1d4ed8", "Madison": "#ea580c", DISPUTED: "#7e22ce"}
INK = "#0f172a"
PLOT_CONFIG = {"displayModeBar": False}

st.markdown(
    """
<style>
.stApp { background: #f8fafc; }
.block-container { padding-top: 2.6rem; padding-bottom: 1rem; max-width: 1400px; }
.hero { background: #0f172a; border-left: 10px solid #facc15; border-radius: 14px;
        padding: 0.8rem 1.4rem; margin-bottom: 0.6rem; }
.hero .tag { color: #facc15; font-size: 0.75rem; font-weight: 800; letter-spacing: 2px; }
.hero .title { color: #ffffff; font-size: 1.65rem; font-weight: 800; line-height: 1.25; }
.cue { background: #fef9c3; border: 2px solid #facc15; border-radius: 12px;
       padding: 0.55rem 1rem; margin: 0.2rem 0 0.7rem 0; color: #0f172a;
       font-size: 1.05rem; display: flex; gap: 0.8rem; align-items: center; }
.cue .time { background: #0f172a; color: #facc15; border-radius: 999px; font-weight: 800;
             padding: 0.15rem 0.8rem; white-space: nowrap; font-size: 0.85rem; }
.cards { display: flex; gap: 0.7rem; margin-bottom: 0.7rem; flex-wrap: wrap; }
.card { flex: 1; min-width: 150px; background: #ffffff; border: 1px solid #cbd5e1;
        border-top: 5px solid var(--accent); border-radius: 12px; padding: 0.5rem 0.9rem; }
.card .label { color: #475569; font-size: 0.75rem; font-weight: 700;
               text-transform: uppercase; letter-spacing: 0.5px; }
.card .value { color: #0f172a; font-size: 1.75rem; font-weight: 800; line-height: 1.2; }
.card .note { color: #475569; font-size: 0.8rem; }
.verdict { border-radius: 12px; padding: 0.7rem 1rem; color: #ffffff; font-weight: 600; }
.verdict b { font-size: 1.15rem; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: #e2e8f0; padding: 6px;
                                    border-radius: 12px; }
.stTabs [data-baseweb="tab"], .stTabs [data-testid="stTab"] {
    height: 44px; border-radius: 8px; padding: 0 18px; }
.stTabs [data-baseweb="tab"] p { font-size: 1rem; font-weight: 700; }
.stTabs [aria-selected="true"] { background: #0f172a !important; }
.stTabs [aria-selected="true"] p { color: #ffffff !important; }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# KOMPONEN UI
# ============================================================
def cue(time_label, text):
    st.markdown(
        f'<div class="cue"><span class="time">⏱ {time_label}</span><span>{text}</span></div>',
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
        title=dict(text=title, x=0, font=dict(size=17, color=INK)),
        margin=dict(t=75, b=50, l=65, r=15),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color=INK, size=13),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""),
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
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
    return 10 ** int(round(np.log10(max(median_sum, 1e-9) / 0.5)))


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
    '<div class="hero"><div class="tag">🕵️ BERKAS KASUS • THE FEDERALIST PAPERS</div>'
    '<div class="title">Siapa penulis asli esai anonim ini?</div></div>',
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
            ("Total berkas", len(df), "esai dalam dataset", INK),
            ("Tersangka 1", n_ham, "esai Hamilton", COLORS["Hamilton"]),
            ("Tersangka 2", n_mad, "esai Madison", COLORS["Madison"]),
            ("Disengketakan", n_disp, "target investigasi", COLORS[DISPUTED]),
            ("Sidik jari", len(feature_cols), "kata tugas", "#facc15"),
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
        fig.update_traces(marker=dict(size=11, opacity=0.85, line=dict(width=1, color="white")))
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
            ("Accuracy", f"{best_res['accuracy']:.1%}", f"{best}, data uji", INK),
            ("Precision", f"{best_res['precision']:.1%}", "rata-rata tertimbang", INK),
            ("Recall", f"{best_res['recall']:.1%}", "rata-rata tertimbang", INK),
            ("F1-Score", f"{best_res['f1']:.1%}", f"macro F1: {best_res['macro_f1']:.1%}", INK),
            ("CV macro F1", f"{best_res['cv_mean']:.1%}",
             f"5 fold, ± {best_res['cv_std']:.1%}", "#facc15"),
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
            text="Skor", color_discrete_sequence=["#94a3b8", INK],
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.add_hline(y=baseline * 100, line_dash="dash", line_color="#dc2626")
        fig.update_yaxes(range=[0, 115], title="%")
        fig.update_xaxes(title="")
        show(style_fig(fig, 340, "Adu performa"))
        st.caption(f"Garis merah: akurasi jika selalu menebak Hamilton ({baseline:.1%}).")

    with c2:
        cm = best_res["cm"]
        fig = go.Figure(
            go.Heatmap(
                z=cm, x=LABELS, y=LABELS, text=cm, texttemplate="<b>%{text}</b>",
                textfont=dict(size=28), colorscale=[[0, "#f1f5f9"], [1, "#1e3a8a"]],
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
    color = "#166534" if good else "#9a3412"
    headline = (
        "✅ Is it good enough? YA, sebagai alat penyaring awal."
        if good
        else "⚠️ Is it good enough? BELUM meyakinkan."
    )
    st.markdown(
        f'<div class="verdict" style="background:{color}"><b>{headline}</b><br>'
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
    cue("3:00–4:00", story)

    agree = int((disp_pred == other_pred).sum())
    cards(
        [
            ("Mirip Madison", disp_mad, f"dari {n_disp} esai", COLORS["Madison"]),
            ("Mirip Hamilton", disp_ham, f"dari {n_disp} esai", COLORS["Hamilton"]),
            ("Rata-rata keyakinan", f"{res_disputed['Keyakinan (%)'].mean():.1f}%",
             f"model {best}", INK),
            ("Dua model sepakat", f"{agree}/{n_disp}", f"cek silang {other}", "#facc15"),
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
                            line=dict(color="white", width=3)),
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
# Contoh tiruan yang ditulis untuk demo, BUKAN kutipan asli The Federalist
PRESETS = {
    "Contoh A: gaya mirip Hamilton": (
        "There is no principle upon which the safety of the union can more properly "
        "depend than upon the vigor of its government. It would be in vain to expect "
        "that the states would consent to every measure which the common interest "
        "may require. There are causes, to which we have already adverted, that would "
        "incline them to prefer their own advantage to that of the whole. An "
        "authority which is to provide for the public defence ought to be equal to "
        "the object, and there can be no limitation of it upon any sound principle."
    ),
    "Contoh B: gaya mirip Madison": (
        "On the other hand, the powers delegated by the proposed Constitution are few "
        "and defined. Those which are to remain in the state governments are numerous "
        "and indefinite. The former will be exercised principally on external "
        "objects, as war, peace, and foreign commerce, and also on the means by which "
        "the several states may be protected. The liberty of the people is secured by "
        "the division of power, and by the dependence of each department on the "
        "people, and not by the good will of those who govern."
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
            "Teks bahasa Inggris", value=PRESETS[preset], height=230, key=f"text_{preset}"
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
                pred, prob = predict_table(best_model, sample)
                label, p_mad = pred[0], prob[0, 1] * 100

                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=p_mad,
                        number=dict(suffix="%", font=dict(size=40)),
                        title=dict(text=f"Lebih mirip <b>{label.upper()}</b>",
                                   font=dict(size=24, color=COLORS[label])),
                        gauge=dict(
                            axis=dict(range=[0, 100], tickvals=[0, 50, 100],
                                      ticktext=["Hamilton", "50", "Madison"]),
                            bar=dict(color=INK, thickness=0.22),
                            steps=[dict(range=[0, 50], color="#93c5fd"),
                                   dict(range=[50, 100], color="#fdba74")],
                        ),
                    )
                )
                fig.update_layout(height=250, margin=dict(t=70, b=10, l=60, r=60),
                                  paper_bgcolor="#ffffff", font=dict(color=INK))
                show(fig)
                st.caption(
                    f"Angka = probabilitas Madison. Hamilton {100 - p_mad:.1f}% • "
                    f"Madison {p_mad:.1f}% • {len(tokens)} kata, {matched} di antaranya kata tugas."
                )
                if (p_mad > 50) != (label == "Madison"):
                    st.caption("Label SVM dan probabilitasnya berbeda arah: kasus di garis batas.")
                if len(tokens) < 500:
                    st.warning("Teks pendek: hasil hanya ilustrasi, angkanya mudah berubah.")

                top = sample.iloc[0].sort_values(ascending=False).head(8).index.tolist()
                means = known.groupby("author")[top].mean()
                fig = go.Figure()
                fig.add_bar(name="Teks Anda", x=top, y=sample[top].iloc[0], marker_color=INK)
                for name in LABELS:
                    fig.add_bar(name=name, x=top, y=means.loc[name], marker_color=COLORS[name])
                fig.update_layout(barmode="group")
                show(style_fig(fig, 250, "Kata dominan: Anda vs para tersangka"))
        else:
            st.info("👈 Pilih contoh, lalu klik **Pindai gaya bahasa**.")

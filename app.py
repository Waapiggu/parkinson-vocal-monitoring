import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import joblib
import io

from features import FEATURE_COUNT, extract_features, load_audio

st.set_page_config(
    page_title="BioAcoustiX | Eksperimen Analisis Tuturan",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .stApp, [data-testid="stAppViewContainer"] {
        background: #F4F7FA;
        color: #172033;
    }

    [data-testid="stHeader"] { background: rgba(244, 247, 250, 0.96); }

    .block-container {
        max-width: 1240px;
        padding: 2rem 2.5rem 3rem;
    }

    h1, h2, h3 { color: #15304B; letter-spacing: -0.02em; }
    h1 { font-size: 2.55rem !important; font-weight: 700 !important; }

    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #D9E2EC;
    }

    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #15304B; }

    div[data-testid="metric-container"] {
        background: #FFFFFF;
        border: 1px solid #D9E2EC;
        padding: 1rem 1.15rem;
        border-radius: 12px;
        box-shadow: 0 3px 12px rgba(21, 48, 75, 0.045);
        min-height: 118px;
    }

    div[data-testid="metric-container"] label {
        color: #526579 !important;
        font-size: 0.82rem !important;
        font-weight: 650 !important;
    }

    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #15304B;
        font-weight: 700;
    }

    [data-testid="stAlert"] { border-radius: 8px; border: 1px solid #D5E0EB; }

    .section-kicker {
        color: #245B78;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.7rem;
        padding-left: 0.7rem;
        border-left: 3px solid #C28B42;
    }

    .hero-panel {
        position: relative;
        overflow: hidden;
        background: linear-gradient(118deg, #E8F1F7 0%, #F7FAFC 60%, #F5F1E9 100%);
        border: 1px solid #D8E3EB;
        border-radius: 16px;
        padding: 1.5rem 1.7rem 1.35rem;
        margin: 0.25rem 0 1rem;
        box-shadow: 0 6px 22px rgba(21, 48, 75, 0.055);
    }

    .hero-panel::after {
        content: "";
        position: absolute;
        width: 220px;
        height: 220px;
        border: 1px solid rgba(36, 91, 120, 0.10);
        border-radius: 50%;
        right: -82px;
        top: -112px;
        box-shadow: 0 0 0 24px rgba(36, 91, 120, 0.025), 0 0 0 50px rgba(36, 91, 120, 0.02);
        pointer-events: none;
    }

    .hero-title {
        color: #15304B;
        font-size: 2.35rem;
        font-weight: 750;
        letter-spacing: -0.045em;
        line-height: 1.1;
        margin: 0.2rem 0 0.45rem;
    }

    .hero-copy {
        color: #40576B;
        max-width: 760px;
        font-size: 1rem;
        line-height: 1.6;
        margin: 0;
    }

    .hero-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-top: 1.15rem;
    }

    .hero-chip {
        color: #29465D;
        background: rgba(255, 255, 255, 0.72);
        border: 1px solid rgba(160, 181, 198, 0.55);
        border-radius: 999px;
        padding: 0.35rem 0.7rem;
        font-size: 0.76rem;
        font-weight: 600;
    }

    .section-heading {
        color: #15304B;
        font-size: 1.3rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 1.3rem 0 0.25rem;
    }

    .analysis-card {
        background: #FFFFFF;
        border: 1px solid #D9E2EC;
        border-left: 4px solid #1D4ED8;
        padding: 1rem 1.15rem;
        border-radius: 10px;
        margin: 0.75rem 0 1rem;
        font-size: 0.92rem;
        line-height: 1.6;
        color: #26384B;
    }

    div.stButton > button[kind="primary"] { background: #15304B; border-color: #15304B; }
    div.stButton > button[kind="primary"]:hover { background: #23496D; border-color: #23496D; }

    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 0.45rem; }
    [data-testid="stTabs"] button[role="tab"] {
        border-radius: 8px 8px 0 0;
        color: #526579;
        font-weight: 600;
    }
    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.75);
        border: 1px solid #D9E2EC;
        border-radius: 10px;
    }

    @media (max-width: 700px) {
        .block-container { padding: 1.2rem 1rem 2rem; }
        .hero-panel { padding: 1.2rem 1.1rem; }
        .hero-title { font-size: 2rem; }
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/speech_model.pkl")
    hc_baseline = np.load("models/hc_baseline.npy")
    classifier = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
    if getattr(classifier, "n_features_in_", None) != FEATURE_COUNT or hc_baseline.shape != (FEATURE_COUNT,):
        raise ValueError("Artefak model tidak cocok dengan versi ekstraksi fitur.")
    if 1 not in classifier.classes_:
        raise ValueError("Model tidak memiliki kelas PD (label 1).")
    return model, hc_baseline, np.asarray(classifier.classes_)

model, hc_baseline, model_classes = load_artifacts()
selected_model = model.named_steps["model"]
selected_model_name = type(selected_model).__name__

if "history" not in st.session_state:
    st.session_state["history"] = []

st.markdown("""
<section class="hero-panel">
    <div class="section-kicker">Prototipe penelitian · Analisis tuturan</div>
    <div class="hero-title">BioAcoustiX</div>
    <p class="hero-copy">Eksplorasi karakteristik akustik tuturan dengan pendekatan pembelajaran mesin, untuk mendukung penelitian awal mengenai suara dan Parkinson.</p>
    <div class="hero-meta">
        <span class="hero-chip">37 subjek pada data pelatihan</span>
        <span class="hero-chip">13 MFCC + 3 fitur akustik</span>
        <span class="hero-chip">Durasi efektif minimal 5 detik</span>
    </div>
</section>
""", unsafe_allow_html=True)
st.info("Untuk penelitian dan edukasi. Keluaran model bukan diagnosis, skrining klinis, atau rekomendasi pengobatan.")
with st.expander("Tentang model dan evaluasi"):
    st.write(
        f"Model aktif: **{selected_model_name}**. Dataset terdiri dari 37 subjek (21 HC dan 16 PD). "
        "Evaluasi nested subject-wise 3×5 menghasilkan balanced accuracy 0,657 "
        "(rerata fold 0,667 ± 0,178). Hasil ini bersifat eksploratif dan belum divalidasi secara eksternal."
    )

with st.sidebar:
    st.markdown("### Input rekaman")
    session_label = st.text_input("Label sesi", value=f"Sesi #{len(st.session_state['history']) + 1}")
    
    tab_mic, tab_file = st.tabs(["Rekam", "Unggah WAV"])
    
    audio_source = None
    source_name = ""

    with tab_mic:
        with st.expander("Protokol perekaman", expanded=True):
            st.markdown(
                "1. Rekam di ruangan tenang dengan mikrofon sekitar 10–15 cm dari mulut.\n"
                "2. Gunakan bahasa dan teks pilihan dengan suara wajar dan jelas.\n"
                "3. Pastikan tuturan efektif sekurangnya 5 detik setelah bagian hening dipangkas.\n"
                "4. Model dilatih pada baca-teks bahasa Inggris, sehingga hasil bahasa lain memiliki keterbatasan."
            )

        with st.expander("Contoh teks bacaan (opsional)"):
            st.write(
                "The North Wind and the Sun were disputing which was the stronger, "
                "when a traveler came along wrapped in a warm cloak. They agreed "
                "that the one who first succeeded in making the traveler take his "
                "cloak off should be considered stronger than the other. Then the "
                "North Wind blew as hard as he could, but the more he blew the more "
                "closely did the traveler fold his cloak around him; and at last the "
                "North Wind gave up the attempt. Then the Sun shone out warmly, and "
                "immediately the traveler took off his cloak. And so the North Wind "
                "was obliged to confess that the Sun was the stronger of the two."
            )

        mic_audio = st.audio_input("Mulai merekam")
        if mic_audio is not None:
            audio_source = mic_audio
            source_name = f"Mic_{session_label.replace(' ', '_')}.wav"

    with tab_file:
        uploaded_file = st.file_uploader("Pilih berkas audio (.wav)", type=["wav"])
        if uploaded_file is not None:
            audio_source = uploaded_file
            source_name = uploaded_file.name

    st.markdown("---")
    if st.button("Hapus riwayat sesi", use_container_width=True):
        st.session_state["history"] = []
        st.rerun()

if audio_source is not None:
    st.audio(audio_source, format="audio/wav")
    
    try:
        audio_source.seek(0)
        y, sr = load_audio(io.BytesIO(audio_source.getvalue()))
        all_features, y_trimmed = extract_features(y, sr, min_duration=5.0)
    except Exception as exc:
        st.warning(f"Audio tidak dapat dianalisis: {exc}")
        all_features = None

    if all_features is not None:
        mfcc_mean = all_features[:13]
        acoustic_feats = all_features[13:]
        positive_idx = list(model_classes).index(1)
        prob_pd = model.predict_proba([all_features])[0][positive_idx] * 100
        badge_color = "#1D4ED8"
        score_note = "Skor ini bersifat eksperimental; bukan probabilitas diagnosis atau ukuran tingkat keparahan."

        if st.sidebar.button("Simpan hasil sesi", type="primary", use_container_width=True):
            st.session_state["history"].append({
                "Sesi": session_label,
                "Sumber": source_name,
                "Skor model PD (%)": round(prob_pd, 2),
                "Jitter (%)": round(acoustic_feats[0], 2),
                "Shimmer (%)": round(acoustic_feats[1], 2),
                "Catatan": "Skor model eksperimental"
            })
            st.sidebar.success("Hasil disimpan pada riwayat sesi.")

        st.markdown('<div class="section-heading">Ringkasan analisis</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Skor model untuk kelas PD", f"{prob_pd:.1f}%", "Bukan probabilitas diagnosis")
        c2.metric("Durasi Tuturan Efektif", f"{len(y_trimmed)/sr:.2f} detik", "Setelah pemangkasan senyap")
        c3.metric("Resolusi Sampling", f"{sr:,} Hz", "13 MFCC + 3 fitur akustik")

        st.markdown(f"""
        <div class="analysis-card" style="border-left-color: {badge_color};">
            <b>Catatan interpretasi:</b> {score_note} Hasil tidak boleh digunakan untuk diagnosis, keputusan pengobatan, atau menggantikan evaluasi tenaga kesehatan.
        </div>
        """, unsafe_allow_html=True)

        a1, a2, a3 = st.columns(3)
        diff_jitter = acoustic_feats[0] - hc_baseline[13]
        diff_shimmer = acoustic_feats[1] - hc_baseline[14]
        diff_f0 = acoustic_feats[2] - hc_baseline[15]

        a1.metric("Jitter Lokal", f"{acoustic_feats[0]:.2f}%", f"{diff_jitter:+.2f}% vs rerata sampel HC", delta_color="off")
        a2.metric("Shimmer Lokal", f"{acoustic_feats[1]:.2f}%", f"{diff_shimmer:+.2f}% vs rerata sampel HC", delta_color="off")
        a3.metric("Frekuensi Dasar Rata-rata (Pitch F0)", f"{acoustic_feats[2]:.1f} Hz", f"{diff_f0:+.1f} Hz vs rerata sampel HC", delta_color="off")

        st.markdown(f"""
        <div class="analysis-card">
            <b>Ringkasan fitur akustik</b><br>
            • <b>Jitter lokal:</b> {acoustic_feats[0]:.2f}%<br>
            • <b>Shimmer lokal:</b> {acoustic_feats[1]:.2f}%<br>
            • <b>Pitch F0 rata-rata:</b> {acoustic_feats[2]:.1f} Hz<br>
            Nilai ini deskriptif dan tidak memiliki ambang klinis yang ditetapkan oleh aplikasi.
        </div>
        """, unsafe_allow_html=True)
        col_gauge, col_mfcc = st.columns([1, 1.6])

        with col_gauge:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_pd,
                number={'suffix': "%", 'font': {'size': 42, 'color': '#172033'}},
                title={'text': "<b>Skor model untuk kelas PD</b>", 'font': {'size': 16, 'color': '#526579'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': "#526579"},
                    'bar': {'color': badge_color},
                    'bgcolor': "#FFFFFF",
                    'borderwidth': 1,
                    'bordercolor': "#D9E2EC",
                    'steps': [{'range': [0, 100], 'color': "#EAF0F6"}],
                }
            ))
            fig_gauge.update_layout(paper_bgcolor="#FFFFFF", height=330, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_gauge, width="stretch")

        with col_mfcc:
            koef_idx = [f"MFCC-{i}" for i in range(1, 14)]
            fig_mfcc = go.Figure()
            fig_mfcc.add_trace(go.Scatter(x=koef_idx, y=hc_baseline[:13], mode='lines+markers', name='Rerata HC pada data pelatihan', line=dict(color='#527A9A', width=2.5, dash='dash'), marker=dict(size=7)))
            fig_mfcc.add_trace(go.Scatter(x=koef_idx, y=mfcc_mean, mode='lines+markers', name='Rekaman saat ini', line=dict(color='#1D4ED8', width=2.5), marker=dict(size=7, symbol='square')))
            fig_mfcc.update_layout(
                title="<b>Koefisien MFCC dibandingkan dengan rerata HC</b>",
                paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#26384B"),
                height=330, margin=dict(l=20, r=20, t=50, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis=dict(gridcolor="#E6ECF2"),
                yaxis=dict(title="Energi spektral", gridcolor="#E6ECF2")
            )
            st.plotly_chart(fig_mfcc, width="stretch")

        mfcc_diffs = np.abs(mfcc_mean - hc_baseline[:13])
        max_idx = int(np.argmax(mfcc_diffs))
        max_coef_name = f"MFCC-{max_idx + 1}"
        euclid_dist = float(np.linalg.norm(mfcc_mean - hc_baseline[:13]))

        st.markdown(f"""
        <div class="analysis-card">
            <b>Analisis koefisien MFCC</b><br>
            Jarak numerik terhadap rerata MFCC sampel HC pelatihan adalah <b>{euclid_dist:.2f}</b>; selisih terbesar ada pada koefisien <b>{max_coef_name}</b>
            (selisih <b>{mfcc_diffs[max_idx]:.2f}</b>). Perbandingan ini hanya deskriptif dan dipengaruhi mikrofon, lingkungan, serta karakteristik rekaman.
        </div>
        """, unsafe_allow_html=True)

        step = max(1, len(y_trimmed) // 3000)
        y_plot = y_trimmed[::step]
        t_plot = np.linspace(0, len(y_trimmed)/sr, num=len(y_plot))

        fig_wave = go.Figure(go.Scatter(x=t_plot, y=y_plot, mode='lines', line=dict(color='#1D4ED8', width=1.2), fill='tozeroy', fillcolor='rgba(29, 78, 216, 0.10)'))
        fig_wave.update_layout(
            title="<b>Bentuk gelombang audio setelah pemangkasan senyap</b>",
            paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#26384B"),
            height=230, margin=dict(l=20, r=20, t=45, b=20),
            xaxis=dict(title="Waktu (detik)", gridcolor="#E6ECF2"),
            yaxis=dict(title="Amplitudo", gridcolor="#E6ECF2")
        )
        st.plotly_chart(fig_wave, width="stretch")

        peak_amp = float(np.max(np.abs(y_trimmed)))
        rms_energy = float(np.sqrt(np.mean(y_trimmed**2)))
        st.markdown(f"""
        <div class="analysis-card">
            <b>Ringkasan sinyal</b><br>
            Sinyal aktif berdurasi <b>{len(y_trimmed)/sr:.2f} detik</b> memiliki amplitudo puncak <b>{peak_amp:.3f}</b> dan energi rata-rata (RMS) <b>{rms_energy:.4f}</b>. 
            Amplitudo puncak dan RMS adalah ringkasan sinyal rekaman, bukan indikator kondisi kesehatan.
        </div>
        """, unsafe_allow_html=True)

else:
    st.info("Rekam atau unggah audio dalam bahasa pilihan dengan tuturan efektif minimal 5 detik setelah bagian hening dipangkas. Model dilatih pada baca-teks bahasa Inggris, sehingga hasil untuk bahasa atau jenis tuturan lain bersifat eksploratif.")

st.markdown("---")
st.markdown('<div class="section-heading">Riwayat analisis sesi</div>', unsafe_allow_html=True)

if len(st.session_state["history"]) > 0:
    df_hist = pd.DataFrame(st.session_state["history"])
    col_chart, col_table = st.columns([1.3, 1.2])
    
    with col_chart:
        fig_trend = go.Figure(go.Scatter(
            x=df_hist["Sesi"], y=df_hist["Skor model PD (%)"],
            mode='lines+markers+text', text=df_hist["Skor model PD (%)"].astype(str) + "%", textposition="top center",
            line=dict(color='#15304B', width=2.5), marker=dict(size=8, color='#FFFFFF', line=dict(width=2, color='#15304B'))
        ))
        fig_trend.update_layout(
            paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#26384B"),
            height=300, margin=dict(l=20, r=20, t=30, b=20),
            yaxis=dict(range=[0, 110], title="Skor model kelas PD (%)", gridcolor="#E6ECF2"),
            xaxis=dict(gridcolor="#E6ECF2")
        )
        st.plotly_chart(fig_trend, width="stretch")
        
    with col_table:
        st.dataframe(df_hist, width="stretch", height=300)
else:
    st.caption("Belum ada sesi yang disimpan. Simpan hasil setelah merekam atau mengunggah berkas.")

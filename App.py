import os
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import librosa
import librosa.display

from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

from birdnetlib.analyzer import Analyzer
from birdnetlib import Recording


# =========================
# Helpers: DSP / Embeddings
# =========================
def bandpass_filter(audio: np.ndarray, sr: int, lowcut: float, highcut: float, order: int = 6) -> np.ndarray:
    sos = butter(order, [lowcut, highcut], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, audio)

def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32)
        m = float(np.max(np.abs(audio)))
        if m > 0:
            audio /= m
    else:
        audio = audio.astype(np.float32)
    return audio

def extract_embeddings_from_wav_path(
    wav_path: Path,
    analyzer: Analyzer,
    low_freq: float,
    high_freq: float,
    order: int = 6
) -> pd.DataFrame:
    sr, audio = wavfile.read(wav_path)
    audio = to_mono_float32(audio)

    nyq = sr / 2
    if low_freq <= 0 or low_freq >= nyq:
        raise ValueError(f"LOW_FREQ={low_freq} inválida para Nyquist={nyq} (sr={sr}).")
    if high_freq >= nyq:
        raise ValueError(f"HIGH_FREQ={high_freq} >= Nyquist={nyq} (sr={sr}).")

    filtered = bandpass_filter(audio, sr, low_freq, high_freq, order=order)

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        wavfile.write(tmp_path, sr, filtered.astype(np.float32))

        rec = Recording(analyzer, str(tmp_path))
        rec.extract_embeddings()

        rows = []
        for emb in rec.embeddings:
            rows.append({
                "start_time": float(emb["start_time"]),
                "end_time": float(emb["end_time"]),
                "embedding": np.asarray(emb["embeddings"], dtype=np.float32),
            })
        df = pd.DataFrame(rows)
        return df

    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                os.remove(tmp_path)
            except Exception:
                pass

def l2_norm(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return v / (np.linalg.norm(v) + eps)

def l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (n + eps)

def build_template_from_ref_parquets(ref_dir: Path) -> np.ndarray:
    ref_files = sorted(ref_dir.glob("*.parquet"))
    if not ref_files:
        raise FileNotFoundError(f"No hay parquets en {ref_dir}")

    all_vecs = []
    for p in ref_files:
        df = pd.read_parquet(p)
        X = np.vstack(df["embedding"].values).astype(np.float32)
        X = l2_normalize_rows(X)
        all_vecs.append(X)

    Xref = np.vstack(all_vecs)
    template = l2_norm(Xref.mean(axis=0).astype(np.float32))
    return template

def score_against_template(df_emb: pd.DataFrame, template: np.ndarray) -> dict:
    X = np.vstack(df_emb["embedding"].values).astype(np.float32)
    X = l2_normalize_rows(X)
    sims = X @ template

    best_idx = int(np.argmax(sims))
    best_start = float(df_emb.iloc[best_idx]["start_time"])
    best_end = float(df_emb.iloc[best_idx]["end_time"])

    return {
        "max_similarity": float(np.max(sims)),
        "p95_similarity": float(np.percentile(sims, 95)),
        "best_start": best_start,
        "best_end": best_end,
    }


# =========================
# Spectrogram plotting
# =========================
def plot_spectrogram(y: np.ndarray, sr: int, fmin: float, fmax: float, title: str):
    n_fft = 2048
    hop_length = 256
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window="hann")
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

    fig = plt.figure(figsize=(12, 5))
    librosa.display.specshow(
        S_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="hz",
        vmin=-80,
        vmax=0,
    )
    plt.ylim(fmin, fmax)
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)
    plt.tight_layout()
    return fig


# =========================
# Streamlit App
# =========================
st.set_page_config(page_title="Tinamu Detector", layout="wide")

st.title("🪶 Tinamu Detector (BirdNET embeddings + similitud)")

with st.sidebar:
    st.header("📌 Rutas de templates (parquets de referencia)")
    minor_ref_dir = st.text_input(
        "Folder parquets referencia Tinamu minor",
        value="/Users/franck/Desktop/BirdNET_test/tinamupresente_embeddings/EnsayoMinorRef"
    )
    major_ref_dir = st.text_input(
        "Folder parquets referencia Tinamu major",
        value="/Users/franck/Desktop/BirdNET_test/tinamupresente_embeddings/EnsayoMajor1"
    )

    st.header("🎚️ Filtros por especie (Hz)")
    st.caption("Asegúrate de usar el MISMO filtro para templates y audios evaluados.")
    minor_low = st.number_input("Minor LOW", value=1500, step=50)
    minor_high = st.number_input("Minor HIGH", value=2200, step=50)
    major_low = st.number_input("Major LOW", value=900, step=50)
    major_high = st.number_input("Major HIGH", value=2000, step=50)

    st.header("✅ Umbrales de decisión")
    thr_minor = st.slider("Umbral p95 Minor", 0.0, 1.0, 0.85, 0.01)
    thr_major = st.slider("Umbral p95 Major", 0.0, 1.0, 0.85, 0.01)

    st.header("📊 Espectrograma")
    spec_fmin = st.number_input("fmin (Hz)", value=0, step=100)
    spec_fmax = st.number_input("fmax (Hz)", value=6000, step=100)

@st.cache_resource
def get_analyzer():
    return Analyzer()

@st.cache_resource
def load_templates(minor_dir: str, major_dir: str):
    minor_template = build_template_from_ref_parquets(Path(minor_dir))
    major_template = build_template_from_ref_parquets(Path(major_dir))
    return minor_template, major_template

analyzer = get_analyzer()

try:
    minor_template, major_template = load_templates(minor_ref_dir, major_ref_dir)
    st.sidebar.success("Templates cargados ✅")
except Exception as e:
    st.sidebar.error(f"No pude cargar templates: {e}")
    minor_template, major_template = None, None


tab1, tab2 = st.tabs(["🎧 Audio individual", "📁 Carga masiva (Excel)"])


# =========================
# TAB 1: Single Audio
# =========================
with tab1:
    st.subheader("Audio individual")
    uploaded = st.file_uploader("Sube un WAV", type=["wav"], accept_multiple_files=False)

    if uploaded is not None:
        # Guardar a temporal
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
            tmp.write(uploaded.read())

        try:
            # Mostrar espectrograma (sin filtro)
            y, sr = librosa.load(str(tmp_wav), sr=None, mono=True)
            if np.max(np.abs(y)) > 0:
                y = y / np.max(np.abs(y))

            fig = plot_spectrogram(y, sr, spec_fmin, spec_fmax, "Espectrograma (visualización)")
            st.pyplot(fig, clear_figure=True)

            if minor_template is None or major_template is None:
                st.warning("Carga bien los templates en el sidebar para poder detectar.")
            else:
                colA, colB = st.columns(2)

                # Embeddings + score Minor
                with st.spinner("Extrayendo embeddings y score para Tinamu minor..."):
                    df_minor = extract_embeddings_from_wav_path(tmp_wav, analyzer, minor_low, minor_high)
                    s_minor = score_against_template(df_minor, minor_template)

                # Embeddings + score Major
                with st.spinner("Extrayendo embeddings y score para Tinamu major..."):
                    df_major = extract_embeddings_from_wav_path(tmp_wav, analyzer, major_low, major_high)
                    s_major = score_against_template(df_major, major_template)

                with colA:
                    st.markdown("### Tinamu minor")
                    st.metric("p95_similarity", f"{s_minor['p95_similarity']:.3f}")
                    st.metric("max_similarity", f"{s_minor['max_similarity']:.3f}")
                    st.write(f"Mejor ventana: {s_minor['best_start']:.1f}–{s_minor['best_end']:.1f} s")

                with colB:
                    st.markdown("### Tinamu major")
                    st.metric("p95_similarity", f"{s_major['p95_similarity']:.3f}")
                    st.metric("max_similarity", f"{s_major['max_similarity']:.3f}")
                    st.write(f"Mejor ventana: {s_major['best_start']:.1f}–{s_major['best_end']:.1f} s")

                # Decisión final
                minor_present = s_minor["p95_similarity"] >= thr_minor
                major_present = s_major["p95_similarity"] >= thr_major

                if minor_present and major_present:
                    label = "✅ Presencia: **AMBOS (minor y major)**"
                    # si quieres elegir 1, toma el mayor p95:
                    # label = "✅ Presencia: **Tinamu minor**" if s_minor["p95_similarity"] > s_major["p95_similarity"] else "✅ Presencia: **Tinamu major**"
                elif minor_present:
                    label = "✅ Presencia: **Tinamu minor**"
                elif major_present:
                    label = "✅ Presencia: **Tinamu major**"
                else:
                    label = "❌ **Sin presencia** (según umbrales actuales)"

                st.markdown("---")
                st.markdown(f"## Resultado: {label}")

        except Exception as e:
            st.error(f"Error procesando audio: {e}")
        finally:
            try:
                os.remove(tmp_wav)
            except Exception:
                pass


# =========================
# TAB 2: Batch (Excel)
# =========================
with tab2:
    st.subheader("Carga masiva de audios (WAV) → Excel con resultados")
    uploads = st.file_uploader("Sube varios WAV", type=["wav"], accept_multiple_files=True)

    if uploads and minor_template is not None and major_template is not None:
        if st.button("Procesar y generar Excel"):
            results = []
            progress = st.progress(0)
            total = len(uploads)

            for i, up in enumerate(uploads, start=1):
                # guardar temporal
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    p = Path(tmp.name)
                    tmp.write(up.read())

                try:
                    df_minor = extract_embeddings_from_wav_path(p, analyzer, minor_low, minor_high)
                    s_minor = score_against_template(df_minor, minor_template)

                    df_major = extract_embeddings_from_wav_path(p, analyzer, major_low, major_high)
                    s_major = score_against_template(df_major, major_template)

                    minor_present = s_minor["p95_similarity"] >= thr_minor
                    major_present = s_major["p95_similarity"] >= thr_major

                    if minor_present and major_present:
                        decision = "AMBOS"
                    elif minor_present:
                        decision = "MINOR"
                    elif major_present:
                        decision = "MAJOR"
                    else:
                        decision = "NINGUNO"

                    results.append({
                        "file": up.name,
                        "decision": decision,

                        "minor_p95": s_minor["p95_similarity"],
                        "minor_max": s_minor["max_similarity"],
                        "minor_best_start": s_minor["best_start"],
                        "minor_best_end": s_minor["best_end"],

                        "major_p95": s_major["p95_similarity"],
                        "major_max": s_major["max_similarity"],
                        "major_best_start": s_major["best_start"],
                        "major_best_end": s_major["best_end"],
                    })

                except Exception as e:
                    results.append({
                        "file": up.name,
                        "decision": "ERROR",
                        "error": str(e)
                    })
                finally:
                    try:
                        os.remove(p)
                    except Exception:
                        pass

                progress.progress(i / total)

            df_out = pd.DataFrame(results).sort_values(
                ["decision", "minor_p95", "major_p95"],
                ascending=[True, False, False],
                na_position="last"
            )

            st.dataframe(df_out, use_container_width=True)

            # Excel in-memory
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                df_out.to_excel(writer, index=False, sheet_name="results")
            buffer.seek(0)

            st.download_button(
                label="⬇️ Descargar Excel",
                data=buffer,
                file_name="tinamu_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
    elif uploads and (minor_template is None or major_template is None):
        st.warning("Primero corrige las rutas de templates en el sidebar.")


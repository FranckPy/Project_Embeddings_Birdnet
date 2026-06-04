import os
import gc
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt
from birdnetlib.analyzer import Analyzer
from birdnetlib import Recording

AUDIO_FOLDER = Path("/Users/franck/Desktop/BirdNET_test/Output_files/Extended_audios/Great_tinamu/Tinamus_major/Audios Umbral")
OUTPUT_DIR = Path("/Users/franck/Desktop/BirdNET_test/Output_files/Extended_audios/Great_tinamu/Tinamus_major/Audios Umbral/Embeddings2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_ENGINE = "pyarrow"
PARQUET_COMPRESSION = "zstd"

LOW_FREQ = 900
HIGH_FREQ = 2200
ORDER = 6

def bandpass_filter(audio, sr, lowcut, highcut, order=6):
    sos = butter(order, [lowcut, highcut], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, audio)

def process_audio_file(audio_path: Path, analyzer: Analyzer):
    tmp_path = None
    try:
        print(f"\n🎧 Procesando archivo: {audio_path.name}")

        sr, audio = wavfile.read(audio_path)

        # mono
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)

        # float32 + normalización
        if np.issubdtype(audio.dtype, np.integer):
            audio = audio.astype(np.float32)
            m = np.max(np.abs(audio))
            if m > 0:
                audio /= m
        else:
            audio = audio.astype(np.float32)

        # validar Nyquist
        nyq = sr / 2
        if HIGH_FREQ >= nyq:
            raise ValueError(f"HIGH_FREQ={HIGH_FREQ} >= Nyquist={nyq}. sr={sr} en {audio_path.name}")

        # filtro
        filtered_audio = bandpass_filter(audio, sr, LOW_FREQ, HIGH_FREQ, ORDER)

        # temporal
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        wavfile.write(tmp_path, sr, filtered_audio.astype(np.float32))
        print(f"✅ Audio filtrado temporal: {tmp_path.name}")

        # embeddings
        recording = Recording(analyzer, str(tmp_path))
        recording.extract_embeddings()

        rows = []
        for emb in recording.embeddings:
            rows.append({
                "file_name": audio_path.name,
                "start_time": float(emb["start_time"]),
                "end_time": float(emb["end_time"]),
                "embedding": np.asarray(emb["embeddings"], dtype=np.float32).tolist()
            })

        df = pd.DataFrame(rows)
        out_path = OUTPUT_DIR / f"{audio_path.stem}.parquet"
        df.to_parquet(out_path, index=False, engine=PARQUET_ENGINE, compression=PARQUET_COMPRESSION)
        print(f"✅ Embeddings guardados en: {out_path}")

        del df, recording, audio, filtered_audio
        gc.collect()

    except Exception as e:
        print(f"❌ Error procesando {audio_path.name}: {e}")

    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                os.remove(tmp_path)
                print(f"🗑️ Temporal eliminado: {tmp_path.name}")
            except Exception:
                pass

if __name__ == "__main__":
    analyzer = Analyzer()
    audio_files = sorted(AUDIO_FOLDER.rglob("*.wav"))
    audio_files = [p for p in audio_files if "_filtrado" not in p.stem and "_filtered" not in p.stem]

    if not audio_files:
        print(f"⚠️ No se encontraron audios en {AUDIO_FOLDER}")
    else:
        print(f"Encontrados {len(audio_files)} archivos de audio.")
        for audio_path in audio_files:
            process_audio_file(audio_path, analyzer)

    print("\n🎯 Proceso completado.")

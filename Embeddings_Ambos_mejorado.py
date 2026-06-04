import argparse
import gc
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from birdnetlib import Recording
from birdnetlib.analyzer import Analyzer
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt


PARQUET_ENGINE = "pyarrow"
PARQUET_COMPRESSION = "zstd"


@dataclass
class ProcessingResult:
    audio_path: Path
    status: str
    message: str
    output_path: Path | None = None
    sample_rate: int | None = None
    n_samples: int | None = None
    n_embeddings: int = 0


def bandpass_filter(audio: np.ndarray, sr: int, lowcut: float, highcut: float, order: int) -> np.ndarray:
    sos = butter(order, [lowcut, highcut], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, audio)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)

    audio = audio.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio /= peak
    return audio


def validate_audio_for_filter(audio: np.ndarray, sr: int, low_freq: float, high_freq: float) -> None:
    if audio.size == 0:
        raise ValueError("el audio está vacío")

    nyquist = sr / 2
    if low_freq <= 0:
        raise ValueError(f"LOW_FREQ debe ser > 0, recibido: {low_freq}")
    if high_freq >= nyquist:
        raise ValueError(f"HIGH_FREQ={high_freq} >= Nyquist={nyquist} para sr={sr}")
    if low_freq >= high_freq:
        raise ValueError(f"LOW_FREQ={low_freq} debe ser menor que HIGH_FREQ={high_freq}")

    # sosfiltfilt requiere suficiente longitud para evitar errores con clips cortos.
    min_samples = 64
    if audio.shape[0] < min_samples:
        raise ValueError(f"audio demasiado corto para filtrar con estabilidad ({audio.shape[0]} muestras)")


def extract_embeddings_rows(recording: Recording, file_name: str) -> list[dict]:
    rows: list[dict] = []
    for emb in recording.embeddings:
        rows.append(
            {
                "file_name": file_name,
                "start_time": float(emb["start_time"]),
                "end_time": float(emb["end_time"]),
                "embedding": np.asarray(emb["embeddings"], dtype=np.float32).tolist(),
            }
        )
    return rows


def process_audio_file(
    audio_path: Path,
    analyzer: Analyzer,
    output_dir: Path,
    low_freq: float,
    high_freq: float,
    order: int,
    overwrite: bool,
) -> ProcessingResult:
    tmp_path: Path | None = None
    out_path = output_dir / f"{audio_path.stem}.parquet"

    if out_path.exists() and not overwrite:
        return ProcessingResult(
            audio_path=audio_path,
            status="skipped",
            message="salida existente, usa --overwrite para regenerar",
            output_path=out_path,
        )

    try:
        print(f"\nProcesando: {audio_path.name}")
        sr, audio = wavfile.read(audio_path)
        audio = normalize_audio(audio)
        validate_audio_for_filter(audio, sr, low_freq, high_freq)

        filtered_audio = bandpass_filter(audio, sr, low_freq, high_freq, order)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        wavfile.write(tmp_path, sr, filtered_audio.astype(np.float32))

        recording = Recording(analyzer, str(tmp_path))
        recording.extract_embeddings()
        rows = extract_embeddings_rows(recording, audio_path.name)

        if not rows:
            return ProcessingResult(
                audio_path=audio_path,
                status="empty",
                message="BirdNET no devolvió embeddings para este archivo",
                sample_rate=sr,
                n_samples=int(audio.shape[0]),
            )

        df = pd.DataFrame(rows)
        df.to_parquet(out_path, index=False, engine=PARQUET_ENGINE, compression=PARQUET_COMPRESSION)

        result = ProcessingResult(
            audio_path=audio_path,
            status="ok",
            message="embeddings guardados",
            output_path=out_path,
            sample_rate=sr,
            n_samples=int(audio.shape[0]),
            n_embeddings=len(rows),
        )

        del df, recording, audio, filtered_audio
        gc.collect()
        return result

    except Exception as exc:
        return ProcessingResult(
            audio_path=audio_path,
            status="error",
            message=str(exc),
            output_path=out_path,
        )

    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def summarize_results(results: list[ProcessingResult], output_dir: Path) -> Path:
    summary_path = output_dir / "processing_summary.csv"
    rows = [
        {
            "file_name": result.audio_path.name,
            "status": result.status,
            "message": result.message,
            "sample_rate": result.sample_rate,
            "n_samples": result.n_samples,
            "n_embeddings": result.n_embeddings,
            "output_path": str(result.output_path) if result.output_path else "",
        }
        for result in results
    ]
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    return summary_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extrae embeddings BirdNET desde archivos WAV filtrados en banda.")
    parser.add_argument("--audio-folder", type=Path, default=Path("/Volumes/TOSHIBA_EXT/SM4"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/Users/franck/Desktop/BirdNET_test/tinamupresente_embeddings/SM4_mejorado"),
    )
    parser.add_argument("--low-freq", type=float, default=900)
    parser.add_argument("--high-freq", type=float, default=2200)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--pattern", default="*.wav", help="Patrón de búsqueda de audio.")
    parser.add_argument("--overwrite", action="store_true", help="Regenera parquets aunque ya existan.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(args.audio_folder.rglob(args.pattern))
    audio_files = [p for p in audio_files if "_filtrado" not in p.stem and "_filtered" not in p.stem]

    if not audio_files:
        print(f"No se encontraron audios en {args.audio_folder}")
        return 1

    print(f"Encontrados {len(audio_files)} archivos.")
    analyzer = Analyzer()
    results: list[ProcessingResult] = []

    for audio_path in audio_files:
        result = process_audio_file(
            audio_path=audio_path,
            analyzer=analyzer,
            output_dir=args.output_dir,
            low_freq=args.low_freq,
            high_freq=args.high_freq,
            order=args.order,
            overwrite=args.overwrite,
        )
        results.append(result)
        print(f"[{result.status.upper()}] {audio_path.name}: {result.message}")

    summary_path = summarize_results(results, args.output_dir)

    ok_count = sum(r.status == "ok" for r in results)
    skipped_count = sum(r.status == "skipped" for r in results)
    empty_count = sum(r.status == "empty" for r in results)
    error_count = sum(r.status == "error" for r in results)

    print("\nResumen final")
    print(f"- OK: {ok_count}")
    print(f"- Skipped: {skipped_count}")
    print(f"- Empty: {empty_count}")
    print(f"- Error: {error_count}")
    print(f"- CSV resumen: {summary_path}")

    return 0 if error_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

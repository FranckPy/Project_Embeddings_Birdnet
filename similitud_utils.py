from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


def l2_norm(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return vector / (np.linalg.norm(vector) + eps)


def l2_normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / (norms + eps)


def read_embedding_matrix(parquet_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(parquet_path)
    required = {"embedding", "start_time", "end_time"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{parquet_path.name} no tiene columnas requeridas: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{parquet_path.name} no contiene filas")

    valid_rows = df["embedding"].notna()
    df = df.loc[valid_rows].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"{parquet_path.name} no contiene embeddings válidos")

    matrix = np.vstack(df["embedding"].apply(lambda x: np.asarray(x, dtype=np.float32)).to_numpy())
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError(f"{parquet_path.name} produjo una matriz inválida con shape {matrix.shape}")
    return df, matrix


def build_template_from_refs(ref_dir: Path) -> tuple[np.ndarray, list[Path]]:
    ref_files = sorted(ref_dir.glob("*.parquet"))
    if not ref_files:
        raise FileNotFoundError(f"No hay parquets de referencia en {ref_dir}")

    matrices = []
    for ref_file in ref_files:
        _, matrix = read_embedding_matrix(ref_file)
        matrices.append(l2_normalize_rows(matrix))

    template = l2_norm(np.vstack(matrices).mean(axis=0))
    return template, ref_files


def score_parquet(parquet_path: Path, template: np.ndarray, hit_threshold: float = 0.75) -> dict:
    df, matrix = read_embedding_matrix(parquet_path)
    sims = l2_normalize_rows(matrix) @ template

    best_idx = int(np.argmax(sims))
    return {
        "file": parquet_path.name,
        "max_similarity": float(np.max(sims)),
        "p95_similarity": float(np.percentile(sims, 95)),
        "hits_ge_threshold": int(np.sum(sims >= hit_threshold)),
        "best_start": float(df.iloc[best_idx]["start_time"]),
        "best_end": float(df.iloc[best_idx]["end_time"]),
    }


def score_directory(
    query_dir: Path,
    template: np.ndarray,
    hit_threshold: float = 0.75,
    exclude_substrings: list[str] | None = None,
) -> pd.DataFrame:
    exclude_substrings = exclude_substrings or []
    query_files = sorted(query_dir.glob("*.parquet"))
    query_files = [p for p in query_files if not any(token in p.stem for token in exclude_substrings)]
    if not query_files:
        raise FileNotFoundError(f"No encontré parquets para evaluar en {query_dir}")

    rows = []
    for parquet_path in query_files:
        rows.append(score_parquet(parquet_path, template, hit_threshold=hit_threshold))

    return pd.DataFrame(rows).sort_values(["p95_similarity", "max_similarity"], ascending=False)


def prepare_scores_for_gmm(df: pd.DataFrame, score_col: str, min_rows: int = 10) -> tuple[pd.DataFrame, np.ndarray]:
    if score_col not in df.columns:
        raise ValueError(f"No existe la columna de score '{score_col}'")

    clean_df = df.copy()
    clean_df[score_col] = pd.to_numeric(clean_df[score_col], errors="coerce")
    clean_df = clean_df.dropna(subset=[score_col]).reset_index(drop=True)

    if len(clean_df) < min_rows:
        raise ValueError(f"Hay muy pocos registros ({len(clean_df)}) para ajustar un GMM estable")

    values = clean_df[score_col].to_numpy(dtype=float)
    if np.allclose(values.std(ddof=0), 0.0):
        raise ValueError(f"La columna {score_col} no tiene varianza suficiente para ajustar un GMM")

    return clean_df, values.reshape(-1, 1)


@dataclass
class GMMResult:
    dataframe: pd.DataFrame
    model: GaussianMixture
    presence_component: int
    threshold_05: float
    posterior_grid: np.ndarray
    score_grid: np.ndarray


def find_threshold_from_gmm(gmm: GaussianMixture, presence_component: int) -> tuple[float, np.ndarray, np.ndarray]:
    cov = np.asarray(gmm.covariances_).reshape(-1)
    means = np.asarray(gmm.means_).reshape(-1)

    spread = float(np.sqrt(np.max(cov)))
    score_grid = np.linspace(float(means.min() - 3 * spread), float(means.max() + 3 * spread), 2000).reshape(-1, 1)
    posterior = gmm.predict_proba(score_grid)[:, presence_component]
    idx = int(np.argmin(np.abs(posterior - 0.5)))
    return float(score_grid[idx, 0]), score_grid.squeeze(), posterior


def fit_presence_gmm(
    df: pd.DataFrame,
    score_col: str,
    prob_threshold: float = 0.70,
    min_rows: int = 10,
    random_state: int = 7,
    n_init: int = 20,
) -> GMMResult:
    clean_df, scores = prepare_scores_for_gmm(df, score_col=score_col, min_rows=min_rows)

    gmm = GaussianMixture(
        n_components=2,
        covariance_type="full",
        random_state=random_state,
        n_init=n_init,
    )
    gmm.fit(scores)

    means = gmm.means_.reshape(-1)
    presence_component = int(np.argmax(means))
    clean_df["presence_prob"] = gmm.predict_proba(scores)[:, presence_component]
    clean_df["presence_pred_gmm"] = (clean_df["presence_prob"] >= prob_threshold).astype(int)

    threshold_05, score_grid, posterior_grid = find_threshold_from_gmm(gmm, presence_component)
    clean_df["presence_pred_thr05"] = (clean_df[score_col] >= threshold_05).astype(int)

    return GMMResult(
        dataframe=clean_df,
        model=gmm,
        presence_component=presence_component,
        threshold_05=threshold_05,
        posterior_grid=posterior_grid,
        score_grid=score_grid,
    )


def compute_dprime(gmm: GaussianMixture) -> float:
    means = gmm.means_.reshape(-1)
    variances = np.asarray(gmm.covariances_).reshape(-1)
    neg_idx = int(np.argmin(means))
    pos_idx = int(np.argmax(means))
    return float(abs(means[pos_idx] - means[neg_idx]) / np.sqrt((variances[pos_idx] + variances[neg_idx]) / 2))

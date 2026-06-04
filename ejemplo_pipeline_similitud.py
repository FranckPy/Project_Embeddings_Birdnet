import argparse
from pathlib import Path

import pandas as pd

from similitud_utils import build_template_from_refs
from similitud_utils import compute_dprime
from similitud_utils import fit_presence_gmm
from similitud_utils import score_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ejemplo reutilizable para scoring de embeddings y ajuste GMM."
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=Path("/Users/franck/Desktop/BirdNET_test/tinamupresente_embeddings/Ensayos_previos/EnsayoMajor1"),
        help="Directorio con parquets de referencia.",
    )
    parser.add_argument(
        "--query-dir",
        type=Path,
        default=Path("/Users/franck/Desktop/BirdNET_test/tinamupresente_embeddings/SM4"),
        help="Directorio con parquets a evaluar.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/franck/Desktop/BirdNET_test/pipeline_similitud_out"),
        help="Carpeta de salida para CSVs.",
    )
    parser.add_argument(
        "--score-col",
        choices=["max_similarity", "p95_similarity"],
        default="p95_similarity",
        help="Métrica usada para el ajuste GMM.",
    )
    parser.add_argument(
        "--hit-threshold",
        type=float,
        default=0.75,
        help="Umbral para contar hits por archivo.",
    )
    parser.add_argument(
        "--prob-threshold",
        type=float,
        default=0.70,
        help="Probabilidad mínima para marcar presencia según GMM.",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=["ref", "Referencia", "Tinamus_major_presente", "TinamuMajor"],
        help="Subcadenas a excluir del set de consulta.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Construyendo template desde referencias...")
    template, ref_files = build_template_from_refs(args.ref_dir)
    print(f"Template listo con {len(ref_files)} archivo(s) de referencia.")

    print("Evaluando carpeta de consulta...")
    scores_df = score_directory(
        query_dir=args.query_dir,
        template=template,
        hit_threshold=args.hit_threshold,
        exclude_substrings=args.exclude,
    ).reset_index(drop=True)

    scores_path = args.out_dir / "scores.csv"
    scores_df.to_csv(scores_path, index=False)
    print(f"CSV de scores guardado en: {scores_path}")

    print(f"Ajustando GMM usando la columna: {args.score_col}")
    gmm_result = fit_presence_gmm(
        df=scores_df,
        score_col=args.score_col,
        prob_threshold=args.prob_threshold,
    )

    gmm_df = gmm_result.dataframe.sort_values(
        ["presence_prob", args.score_col, "max_similarity"],
        ascending=False,
    ).reset_index(drop=True)
    gmm_path = args.out_dir / "scores_gmm.csv"
    gmm_df.to_csv(gmm_path, index=False)

    positives_df = gmm_df[gmm_df["presence_pred_gmm"] == 1].copy()
    positives_path = args.out_dir / "scores_gmm_positivos.csv"
    positives_df.to_csv(positives_path, index=False)

    dprime = compute_dprime(gmm_result.model)
    summary = pd.DataFrame(
        [
            {
                "ref_dir": str(args.ref_dir),
                "query_dir": str(args.query_dir),
                "score_col": args.score_col,
                "hit_threshold": args.hit_threshold,
                "prob_threshold": args.prob_threshold,
                "n_scores": len(scores_df),
                "n_positive_gmm": int(gmm_df["presence_pred_gmm"].sum()),
                "threshold_05": gmm_result.threshold_05,
                "dprime": dprime,
            }
        ]
    )
    summary_path = args.out_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\nResumen")
    print(f"- Scores evaluados: {len(scores_df)}")
    print(f"- Positivos GMM: {int(gmm_df['presence_pred_gmm'].sum())}")
    print(f"- Umbral aproximado p=0.5: {gmm_result.threshold_05:.4f}")
    print(f"- d-prime: {dprime:.4f}")
    print(f"- CSV scores: {scores_path}")
    print(f"- CSV GMM: {gmm_path}")
    print(f"- CSV positivos: {positives_path}")
    print(f"- CSV resumen: {summary_path}")

    print("\nTop 10")
    cols = [
        "file",
        "max_similarity",
        "p95_similarity",
        "hits_ge_threshold",
        "presence_prob",
        "presence_pred_gmm",
        "presence_pred_thr05",
        "best_start",
        "best_end",
    ]
    cols = [col for col in cols if col in gmm_df.columns]
    print(gmm_df[cols].head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

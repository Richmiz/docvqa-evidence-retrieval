from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.retrieval.fusion_search import (
    _evaluate,
    _rrf_rankings,
    _sha256,
    _write_gain_loss,
    _write_prediction_rows,
    _write_question_type_metrics,
    _write_tuning_csv,
    load_prediction_pairs,
    paired_bootstrap_rows,
)


def run_locked_fusion(config: dict[str, Any]) -> dict[str, Any]:
    hybrid = config["hybrid_retrieval"]
    if str(hybrid.get("mode")) != "apply_locked_final":
        raise ValueError("Final hybrid requires mode='apply_locked_final'")
    lock_path = Path(hybrid["development_lock_path"])
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if not bool(lock.get("development_only")):
        raise ValueError("Fusion lock is not marked development_only")

    candidate_depth = int(lock["candidate_depth"])
    output_top_k = int(lock["output_top_k"])
    rrf = lock["rrf"]
    text_path = Path(hybrid["text_predictions_path"])
    visual_path = Path(hybrid["visual_predictions_path"])
    pairs = load_prediction_pairs(text_path, visual_path, candidate_depth)
    rankings = _rrf_rankings(
        pairs,
        k=int(rrf["k"]),
        text_weight=float(rrf["text_weight"]),
        visual_weight=float(rrf["visual_weight"]),
        candidate_depth=candidate_depth,
        output_top_k=output_top_k,
    )
    _write_prediction_rows(
        hybrid["rrf_predictions_path"],
        pairs,
        rankings,
        system_name="BM25 + ColQwen locked reciprocal-rank fusion",
    )
    metrics = {
        "run_name": config["experiment"]["name"],
        "system": "BM25 + ColQwen locked reciprocal-rank fusion",
        "queries": len(pairs),
        "candidate_depth": candidate_depth,
        "top_k": output_top_k,
        "rrf_k": int(rrf["k"]),
        "text_weight": float(rrf["text_weight"]),
        "visual_weight": float(rrf["visual_weight"]),
        "development_selection_reused_without_retuning": True,
        **_evaluate(pairs, rankings),
    }
    _write_tuning_csv([metrics], hybrid["rrf_metrics_path"])
    _write_gain_loss(pairs, rankings, hybrid["gain_loss_path"])
    systems = {
        "BM25 OCR-text retrieval": [list(pair.text_hits[:output_top_k]) for pair in pairs],
        "ColQwen visual retrieval": [list(pair.visual_hits[:output_top_k]) for pair in pairs],
        "RRF hybrid": rankings,
    }
    _write_question_type_metrics(pairs, systems, hybrid["question_type_path"])
    bootstrap = paired_bootstrap_rows(
        pairs,
        systems,
        samples=int(hybrid.get("bootstrap_samples", 2000)),
        seed=int(hybrid.get("bootstrap_seed", 42)),
    )
    _write_tuning_csv(bootstrap, hybrid["bootstrap_path"])

    run_record = {
        "development_selection_reused_without_retuning": True,
        "development_lock_path": str(lock_path),
        "development_lock_sha256": _sha256(lock_path),
        "text_predictions_path": str(text_path),
        "text_predictions_sha256": _sha256(text_path),
        "visual_predictions_path": str(visual_path),
        "visual_predictions_sha256": _sha256(visual_path),
        "output_predictions_path": str(hybrid["rrf_predictions_path"]),
        "locked_rrf": {
            "k": int(rrf["k"]),
            "text_weight": float(rrf["text_weight"]),
            "visual_weight": float(rrf["visual_weight"]),
        },
        "metrics": metrics,
    }
    record_path = Path(hybrid["final_run_record_path"])
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(
        json.dumps(run_record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return run_record


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the development-locked RRF configuration to final-test predictions."
    )
    parser.add_argument(
        "--config",
        default="configs/docvqa_test.yaml",
    )
    args = parser.parse_args()
    print(json.dumps(run_locked_fusion(load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()

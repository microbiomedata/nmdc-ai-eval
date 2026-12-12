#!/usr/bin/env python3
"""Evaluate the submission suggestor on curated cases with a configurable LLM judge."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import llm
from dotenv import load_dotenv

from nmdc_ai_eval.llm_judge import (
    evaluate_case,
    load_rubric,
    resolve_suggestor_provider,
)
from nmdc_ai_eval.submission_curation import TARGET_SLOTS, load_cases

HERE = Path(__file__).parent
CURATED_CASES = HERE.parent / "curated-submissions" / "cases"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--curated-dir",
        type=Path,
        default=CURATED_CASES,
        help="Curated cases to score, as written by `just curate-submissions`.",
    )
    parser.add_argument("--rubric-file", type=Path, default=HERE / "judge-rubric.yaml")
    parser.add_argument("--output-dir", type=Path, default=HERE / "pipeline-results")
    parser.add_argument(
        "--version",
        type=int,
        default=0,
        help="Output version folder (default: 00).",
    )
    parser.add_argument(
        "--suggestor-provider",
        choices=("auto", "gcp", "pnnl", "cborg"),
        default="auto",
        help="Suggestor provider; auto-detect when exactly one is configured.",
    )
    parser.add_argument(
        "--suggestor-model",
        help="Provider-specific suggestor model; defaults to the suggestor package's provider default.",
    )
    parser.add_argument(
        "--judge-model",
        default="gpt-5.2",
        help="Judge model with support for structured output recommended.",
    )
    args = parser.parse_args()
    if args.version < 0:
        parser.error("--version must be a non-negative integer.")

    load_dotenv()
    try:
        suggestor_provider = resolve_suggestor_provider(args.suggestor_provider)
        cases = load_cases(args.curated_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    rubric = load_rubric(str(args.rubric_file))

    suggestor_model_label = args.suggestor_model or "provider default"
    print(
        f"Scoring {len(cases)} cases "
        f"(suggestor: {suggestor_provider}/{suggestor_model_label}; judge: {args.judge_model})"
    )
    results = []
    for case in cases:
        # Keep judge instances isolated: each case gets a new model object
        # and a prompt containing only that case's context.
        judge_model = llm.get_model(args.judge_model)
        result = evaluate_case(
            case=case,
            suggestor_provider=suggestor_provider,
            suggestor_model=args.suggestor_model,
            judge_model=judge_model,
            judge_model_name=args.judge_model,
            rubric=rubric,
        )
        results.append(result)
        # The count for the env triad shows a case whose rows the suggestor did not find.
        suggestions = result["suggestor_response"]["metadata_fields"]
        for_triad = sum(1 for suggestion in suggestions if suggestion["field_name"] in TARGET_SLOTS)
        print(
            f"  {case.case_id}: mean judge score {result['mean_score']}/4 "
            f"(suggestions: {len(suggestions)}, for the env triad: {for_triad})"
        )

    version_dir = args.output_dir / f"{args.version:02d}"
    version_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_path = version_dir / f"results-{timestamp}.json"
    output_path.write_text(
        json.dumps(
            {
                "eval_name": "submission-suggestor-judge",
                "timestamp": timestamp,
                "suggestor_provider": suggestor_provider,
                "suggestor_model": args.suggestor_model,
                "judge_model": args.judge_model,
                "rubric": rubric,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()

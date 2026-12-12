#!/usr/bin/env python3
"""Fetch the submissions listed in submission-ids.txt and curate each into eval cases.

    raw/<id>.json     the portal's responses, verbatim. Fetched once, then reused.
    cases/<id>.json   the cases curated from that snapshot. Rewritten on every run.

Usage:
    just curate-submissions              # fetch what is missing, curate everything
    just curate-submissions --refresh    # fetch every submission again first

Fetching needs NMDC_DATA_PORTAL_REFRESH_TOKEN (see .env.example). Curating a snapshot that is already in raw/
needs no credentials, so the rules in nmdc_ai_eval.submission_curation can change and be
reapplied offline.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from nmdc_ai_eval.submission_api import (
    SubmissionApiClient,
    SubmissionApiError,
    client_from_env,
    load_submission_ids,
)
from nmdc_ai_eval.submission_curation import CuratedCase, curate, save_cases, withhold_env_triad

HERE = Path(__file__).parent
IDS_FILE = HERE / "submission-ids.txt"
RAW_DIR = HERE / "raw"
CASES_DIR = HERE / "cases"


def fetch_snapshots(client: SubmissionApiClient, submission_ids: list[str]) -> None:
    """Fetch each submission and save what the portal returned. A failure is reported, not fatal."""
    print(f"Fetching {len(submission_ids)} submission(s) from {client.base_url}")
    for submission_id in submission_ids:
        try:
            snapshot = client.fetch_snapshot(submission_id)
        except SubmissionApiError as exc:
            print(f"  {submission_id}  FAILED: {exc}")
            continue
        path = RAW_DIR / f"{submission_id}.json"
        path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n")
        print(f"  {submission_id}  fetched")


def describe(case: CuratedCase) -> str:
    """One line on how much of a case can be scored."""
    view = case.view(withhold_env_triad)
    with_triad = sum(1 for sample in view.samples if view.triad(sample["id"]))
    return (
        f"    {case.sample_data_slot:<24} {len(case.rows):>4} samples, "
        f"{with_triad:>4} with a full env triad, {len(case.filled_slots):>3} optional slots filled"
    )


def curate_snapshot(submission_id: str) -> list[CuratedCase]:
    """Curate one saved snapshot, write its cases, and print what they hold."""
    snapshot: dict[str, Any] = json.loads((RAW_DIR / f"{submission_id}.json").read_text())
    cases = curate(snapshot)
    save_cases(cases, CASES_DIR / f"{submission_id}.json")
    print(f"  {submission_id}  {snapshot['submission']['study_form']['studyName'][:70]}")
    for case in cases:
        print(describe(case))
    if not cases:
        print("    no environmental tab with sample rows, so nothing to curate")
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids-file", type=Path, default=IDS_FILE, help="file listing submission IDs, one per line")
    parser.add_argument("--refresh", action="store_true", help="fetch submissions again even if raw/ has them")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print bounded API response diagnostics to stderr; submission contents may be sensitive",
    )
    args = parser.parse_args()

    submission_ids = load_submission_ids(args.ids_file)
    RAW_DIR.mkdir(exist_ok=True)
    CASES_DIR.mkdir(exist_ok=True)

    to_fetch = [i for i in submission_ids if args.refresh or not (RAW_DIR / f"{i}.json").exists()]
    if to_fetch:
        try:
            client = client_from_env(debug=args.debug)
        except ValueError as exc:
            # No refresh token in the environment, or a portal URL that is not HTTPS.
            raise SystemExit(f"Error: {exc}") from exc
        fetch_snapshots(client, to_fetch)

    # cases/ mirrors the ID list: a submission taken off the list drops out of the evals.
    for stale in CASES_DIR.glob("*.json"):
        if stale.stem not in submission_ids:
            stale.unlink()

    fetched = [i for i in submission_ids if (RAW_DIR / f"{i}.json").exists()]
    print(f"\nCurating {len(fetched)} submission(s) into {CASES_DIR}")
    n_cases = sum(len(curate_snapshot(submission_id)) for submission_id in fetched)
    print(f"\n{n_cases} case(s) from {len(fetched)} of {len(submission_ids)} listed submission(s).")

    if len(fetched) < len(submission_ids):
        raise SystemExit("Some listed submissions could not be fetched; see FAILED above.")


if __name__ == "__main__":
    main()

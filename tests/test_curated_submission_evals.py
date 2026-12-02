"""Tests that the curate command fetches, curates and reports. No network: the portal is stubbed."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from nmdc_ai_eval.submission_curation import load_cases
from nmdc_ai_eval.submission_portal import PortalCredentialsMissing, PortalEndpoint, PortalRequestFailed
from tests.portal_snapshot import snapshot

DATASETS = Path(__file__).parent.parent / "datasets"

LISTED_ID = "210a0035-c339-4090-be2a-e3bd99321103"
OTHER_LISTED_ID = "181d0ef7-e798-4342-ae50-0ef090577b77"
DELISTED_ID = "12f7cb12-1242-451e-9a29-4abeae0533ba"


def load_script(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem + "_under_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- The curate command ---


@pytest.fixture
def curate_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """curate.py pointed at a temporary raw/ and cases/, listing two submissions."""
    script = load_script(DATASETS / "curated-submissions" / "curate.py")
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(f"{LISTED_ID}\n{OTHER_LISTED_ID}\n")
    monkeypatch.setattr(script, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(script, "CASES_DIR", tmp_path / "cases")
    monkeypatch.setattr(script, "endpoint_from_env", lambda: PortalEndpoint("https://example.invalid", "token"))
    monkeypatch.setattr(sys, "argv", ["curate.py", "--ids-file", str(ids_file)])
    return script


def stub_portal(script: ModuleType, monkeypatch: pytest.MonkeyPatch, unreadable: tuple[str, ...] = ()) -> list[str]:
    """Replace the portal with one that serves the made-up snapshot; return the list of fetches."""
    fetched: list[str] = []

    class FakeClient:
        def __init__(self, endpoint: PortalEndpoint) -> None:
            self.endpoint = endpoint

        def fetch_snapshot(self, submission_id: str) -> dict[str, Any]:
            if submission_id in unreadable:
                raise PortalRequestFailed("HTTP 403: your portal account cannot read this submission")
            fetched.append(submission_id)
            return snapshot()

    monkeypatch.setattr(script, "PortalClient", FakeClient)
    return fetched


def test_curate_fetches_only_what_raw_lacks_and_keeps_cases_in_step_with_the_list(
    curate_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir, cases_dir = curate_script.RAW_DIR, curate_script.CASES_DIR
    raw_dir.mkdir()
    cases_dir.mkdir()
    (raw_dir / f"{LISTED_ID}.json").write_text(json.dumps(snapshot()))
    (cases_dir / f"{DELISTED_ID}.json").write_text("[]")
    fetched = stub_portal(curate_script, monkeypatch)

    curate_script.main()

    assert fetched == [OTHER_LISTED_ID]
    assert sorted(path.stem for path in cases_dir.glob("*.json")) == sorted([LISTED_ID, OTHER_LISTED_ID])
    assert len(load_cases(cases_dir)) == 4  # two cases from each of the two snapshots


def test_curate_reports_a_submission_it_cannot_read_and_still_curates_the_rest(
    curate_script: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stub_portal(curate_script, monkeypatch, unreadable=(OTHER_LISTED_ID,))

    with pytest.raises(SystemExit, match="could not be fetched"):
        curate_script.main()

    assert f"{OTHER_LISTED_ID}  FAILED: HTTP 403" in capsys.readouterr().out
    assert [path.stem for path in curate_script.CASES_DIR.glob("*.json")] == [LISTED_ID]


def test_curate_without_a_token_says_what_to_set(curate_script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_token() -> PortalEndpoint:
        raise PortalCredentialsMissing("NMDC_DATA_PORTAL_REFRESH_TOKEN is not set.")

    monkeypatch.setattr(curate_script, "endpoint_from_env", no_token)

    with pytest.raises(SystemExit, match="NMDC_DATA_PORTAL_REFRESH_TOKEN is not set"):
        curate_script.main()

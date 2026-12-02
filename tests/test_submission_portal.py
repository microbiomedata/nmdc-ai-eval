"""Tests for the submission portal reader. No network: HTTP is stubbed at the json-fetch boundary."""

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from nmdc_ai_eval import submission_portal as portal
from nmdc_ai_eval.submission_portal import (
    PortalClient,
    PortalCredentialsMissing,
    PortalEndpoint,
    PortalRequestFailed,
    endpoint_from_env,
    load_submission_ids,
)

# An obviously-fake token for a non-routable host. S106 flags the keyword name, not the value.
ENDPOINT = PortalEndpoint(base_url="https://example.invalid", refresh_token="refresh-me")  # noqa: S106

SUBMISSION_ID = "210a0035-c339-4090-be2a-e3bd99321103"


def test_repr_does_not_leak_the_token() -> None:
    assert "refresh-me" not in repr(ENDPOINT)
    assert "<redacted>" in repr(ENDPOINT)


def test_endpoint_from_env_defaults_to_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NMDC_DATA_PORTAL_REFRESH_TOKEN", "token")
    monkeypatch.delenv("NMDC_DATA_PORTAL_URL", raising=False)
    assert endpoint_from_env(load_dotenv_file=False).base_url == "https://data.microbiomedata.org"


def test_endpoint_from_env_reads_another_portal_and_strips_the_slash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NMDC_DATA_PORTAL_REFRESH_TOKEN", "token")
    monkeypatch.setenv("NMDC_DATA_PORTAL_URL", "https://data-dev.microbiomedata.org/")
    assert endpoint_from_env(load_dotenv_file=False).base_url == "https://data-dev.microbiomedata.org"


def test_endpoint_from_env_names_the_missing_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NMDC_DATA_PORTAL_REFRESH_TOKEN", raising=False)
    with pytest.raises(PortalCredentialsMissing, match="NMDC_DATA_PORTAL_REFRESH_TOKEN"):
        endpoint_from_env(load_dotenv_file=False)


def test_load_submission_ids_skips_comments_and_blank_lines(tmp_path: Path) -> None:
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(f"# a comment\n\n{SUBMISSION_ID}  # why this one\n181D0EF7-E798-4342-AE50-0EF090577B77\n")
    assert load_submission_ids(ids_file) == [SUBMISSION_ID, "181d0ef7-e798-4342-ae50-0ef090577b77"]


def test_load_submission_ids_points_at_the_line_that_is_not_a_uuid(tmp_path: Path) -> None:
    """The ID as it appears in issue 156: nine hex digits in the first group."""
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(f"{SUBMISSION_ID}\n380f5752b-e8d3-453f-9a47-f48210ed6ffc\n")
    with pytest.raises(ValueError, match=r"ids\.txt:2: '380f5752b-e8d3-453f-9a47-f48210ed6ffc' is not a UUID"):
        load_submission_ids(ids_file)


def test_load_submission_ids_rejects_a_repeat(tmp_path: Path) -> None:
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(f"{SUBMISSION_ID}\n{SUBMISSION_ID}\n")
    with pytest.raises(ValueError, match="listed twice"):
        load_submission_ids(ids_file)


def test_fetch_snapshot_signs_in_once_then_reads_the_submission_and_each_sample_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = {
        "/auth/refresh": {"access_token": "access"},
        f"/api/metadata_submission/{SUBMISSION_ID}": {
            "id": SUBMISSION_ID,
            "sample_sets": [{"id": "set-a"}, {"id": "set/b"}],
        },
        "/api/metadata_submission/sample_set/set-a": {"id": "set-a", "sample_data": {"data": {}}},
        "/api/metadata_submission/sample_set/set%2Fb": {"id": "set/b", "sample_data": {"data": {}}},
    }
    calls: list[tuple[str, dict[str, str], Any]] = []

    def fake_request(url: str, *, headers: dict[str, str], body: Any = None) -> Any:
        path = url.removeprefix(ENDPOINT.base_url)
        calls.append((path, headers, body))
        return replies[path]

    monkeypatch.setattr(portal, "_request_json", fake_request)

    snapshot = PortalClient(ENDPOINT).fetch_snapshot(SUBMISSION_ID)

    assert snapshot["source"] == ENDPOINT.base_url
    assert snapshot["submission"]["id"] == SUBMISSION_ID
    assert [sample_set["id"] for sample_set in snapshot["sample_sets"]] == ["set-a", "set/b"]
    assert snapshot["fetched_at"].endswith("+00:00")
    # One sign-in, carrying the refresh token; every read after it carries the access token.
    assert calls[0] == ("/auth/refresh", {}, {"refresh_token": "refresh-me"})
    assert [path for path, _, _ in calls].count("/auth/refresh") == 1
    assert all(headers == {"Authorization": "Bearer access"} and body is None for _, headers, body in calls[1:])


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> "_FakeResponse":
        return self


def test_request_json_posts_a_body_and_names_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        seen.update(method=request.get_method(), data=request.data, agent=request.get_header("User-agent"))
        return _FakeResponse(json.dumps({"ok": True}).encode())

    monkeypatch.setattr(portal.urllib.request, "urlopen", fake_urlopen)

    assert portal._request_json("https://example.invalid/auth/refresh", headers={}, body={"a": 1}) == {"ok": True}
    assert seen == {"method": "POST", "data": b'{"a": 1}', "agent": "nmdc-ai-eval"}


def test_request_json_explains_a_404_without_echoing_the_response(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b"private detail"))  # type: ignore[arg-type]

    monkeypatch.setattr(portal.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(PortalRequestFailed, match="HTTP 404 .* check the ID") as raised:
        portal._request_json("https://example.invalid/api/metadata_submission/x", headers={})
    assert "private detail" not in str(raised.value)


def test_request_json_reports_a_portal_it_cannot_reach(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> Any:
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(portal.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(PortalRequestFailed, match="Could not reach .*no route to host"):
        portal._request_json("https://example.invalid/auth/refresh", headers={})

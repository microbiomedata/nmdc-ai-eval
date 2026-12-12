"""Tests for the submission portal API client. No network: ``requests.request`` is stubbed."""

import copy
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from nmdc_ai_eval import submission_api
from nmdc_ai_eval.submission_api import (
    SubmissionApiClient,
    SubmissionApiError,
    client_from_env,
    load_submission_ids,
)

REQUEST = "nmdc_ai_eval.submission_api.requests.request"
SUBMISSION_ID = "210a0035-c339-4090-be2a-e3bd99321103"


def _response(payload: object) -> MagicMock:
    response = MagicMock(status_code=200)
    response.json.return_value = payload
    response.text = json.dumps(payload)
    return response


# --- The client, from the environment ---


def test_client_from_env_defaults_to_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NMDC_DATA_PORTAL_REFRESH_TOKEN", "token")
    monkeypatch.delenv("NMDC_DATA_PORTAL_URL", raising=False)
    assert client_from_env(load_dotenv_file=False).base_url == "https://data.microbiomedata.org"


def test_client_from_env_reads_another_portal_and_strips_the_slash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NMDC_DATA_PORTAL_REFRESH_TOKEN", "token")
    monkeypatch.setenv("NMDC_DATA_PORTAL_URL", "https://data-dev.microbiomedata.org/")
    assert client_from_env(load_dotenv_file=False).base_url == "https://data-dev.microbiomedata.org"


def test_client_from_env_names_the_missing_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NMDC_DATA_PORTAL_REFRESH_TOKEN", raising=False)
    with pytest.raises(ValueError, match="NMDC_DATA_PORTAL_REFRESH_TOKEN is not set"):
        client_from_env(load_dotenv_file=False)


def test_client_from_env_passes_debug_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NMDC_DATA_PORTAL_REFRESH_TOKEN", "token")
    monkeypatch.delenv("NMDC_DATA_PORTAL_URL", raising=False)
    assert client_from_env(load_dotenv_file=False).debug is False
    assert client_from_env(load_dotenv_file=False, debug=True).debug is True


# --- The list of submissions ---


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


# --- Fetching ---


def test_fetch_submission_exchanges_refresh_token_then_uses_access_token() -> None:
    with patch(
        REQUEST,
        side_effect=[
            _response({"access_token": "access-token"}),
            _response({"id": "nmdc:sub-1", "study_form": {}}),
        ],
    ) as mocked_request:
        api = SubmissionApiClient("https://data.example.org/", "refresh-token")
        submission = api.fetch_submission("nmdc:sub-1")

    assert submission == {"id": "nmdc:sub-1", "study_form": {}}
    refresh_request, fetch_request = mocked_request.call_args_list
    assert refresh_request.args == ("POST", "https://data.example.org/auth/refresh")
    assert refresh_request.kwargs["json"] == {"refresh_token": "refresh-token"}
    assert fetch_request.args == (
        "GET",
        "https://data.example.org/api/metadata_submission/nmdc%3Asub-1",
    )
    assert fetch_request.kwargs["headers"]["Authorization"].startswith("Bearer ")
    assert refresh_request.kwargs["timeout"] == 30.0
    assert mocked_request.call_count == 2


def test_fetch_snapshot_returns_the_submission_and_each_sample_set_as_the_api_sent_them() -> None:
    submission = {
        "id": SUBMISSION_ID,
        "study_form": {"studyName": "Test study", "description": "Soil samples"},
        "sample_sets": [{"id": "set-a", "templates": ["soil"]}, {"id": "set/b", "templates": ["water"]}],
    }
    set_a = {
        "id": "set-a",
        "multi_omics_form": {"JGIStudyId": "500001"},
        "sample_environment_form": {"packageName": ["soil"]},
        "sample_data": {"data": {"soil_data": [{"samp_name": "sample-a"}]}},
    }
    set_b = {"id": "set/b", "sample_data": {"data": {"water_data": []}}}
    sent = copy.deepcopy([submission, set_a, set_b])
    with patch(
        REQUEST,
        side_effect=[
            _response({"access_token": "access-token"}),
            _response(submission),
            _response(set_a),
            _response(set_b),
        ],
    ) as mocked_request:
        snapshot = SubmissionApiClient("https://data.example.org", "refresh-token").fetch_snapshot(SUBMISSION_ID)

    assert snapshot["source"] == "https://data.example.org"
    assert snapshot["fetched_at"].endswith("+00:00")
    # Nothing is reshaped on the way: these are the two objects the suggestor's pipelines take.
    assert [snapshot["submission"], *snapshot["sample_sets"]] == sent
    # One sign-in, then the submission and each sample set it lists, in order.
    assert [call.args for call in mocked_request.call_args_list] == [
        ("POST", "https://data.example.org/auth/refresh"),
        ("GET", f"https://data.example.org/api/metadata_submission/{SUBMISSION_ID}"),
        ("GET", "https://data.example.org/api/metadata_submission/sample_set/set-a"),
        ("GET", "https://data.example.org/api/metadata_submission/sample_set/set%2Fb"),
    ]
    for read in mocked_request.call_args_list[1:]:
        assert read.kwargs["headers"] == {"Authorization": "Bearer access-token"}


def test_api_client_rejects_empty_refresh_token() -> None:
    with pytest.raises(ValueError, match="refresh token is required"):
        SubmissionApiClient("https://data.example.org", " ")


def test_api_client_rejects_non_https_base_urls() -> None:
    with pytest.raises(ValueError, match="absolute HTTPS"):
        SubmissionApiClient("file:///tmp/submissions", "refresh-token")


def test_api_client_surfaces_http_error_body_without_scrubbing() -> None:
    api = SubmissionApiClient("https://data.example.org", "refresh-token")
    response = MagicMock(status_code=403, text='{"detail":"Invalid refresh-token"}')
    error = requests.HTTPError("Denied", response=response)
    with (
        patch(REQUEST, side_effect=error),
        pytest.raises(SubmissionApiError, match=r'HTTP 403\. Response body: \{"detail":"Invalid refresh-token"\}'),
    ):
        api.fetch_submission("submission-1")


def test_api_client_truncates_long_http_error_body() -> None:
    response = MagicMock(status_code=403, text="x" * 2000)
    error = requests.HTTPError("Denied", response=response)
    with (
        patch(REQUEST, side_effect=error),
        pytest.raises(SubmissionApiError, match=r"\.\.\. \[truncated\]"),
    ):
        SubmissionApiClient("https://data.example.org", "refresh-token").fetch_submission("id")


def test_api_client_reports_a_portal_it_cannot_reach() -> None:
    with (
        patch(REQUEST, side_effect=requests.ConnectionError("no route to host")),
        pytest.raises(SubmissionApiError, match="NMDC API request failed: no route to host"),
    ):
        SubmissionApiClient("https://data.example.org", "refresh-token").fetch_submission("id")


def test_api_client_rejects_refresh_response_without_access_token() -> None:
    with patch(REQUEST, return_value=_response({})):
        api = SubmissionApiClient("https://data.example.org", "refresh-token")
        with pytest.raises(ValueError, match="did not contain an access token"):
            api.fetch_submission("submission-1")


def test_api_client_debug_logs_response_and_redacts_known_credentials(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch(
        REQUEST,
        return_value=_response(
            {
                "access_token": "secret-access-token",
                "refresh_token": "another-token",
                "message": "secret-refresh-token",
            }
        ),
    ):
        api = SubmissionApiClient("https://data.example.org", "secret-refresh-token", debug=True)
        api.access_token = "secret" + "-access-token"
        api._request_json("GET", "https://data.example.org/api/test")

    output = capsys.readouterr().err
    assert "GET /api/test returned HTTP 200" in output
    assert '"access_token": "[REDACTED]"' in output
    assert "secret-access-token" not in output
    assert "secret-refresh-token" not in output
    assert '"refresh_token": "another-token"' in output


def test_api_client_reuses_access_token_until_near_expiry() -> None:
    with patch(
        REQUEST,
        side_effect=[
            _response({"access_token": "access-token"}),
            _response({"id": "first", "study_form": {}}),
            _response({"id": "second", "study_form": {}}),
        ],
    ) as mocked_request:
        api = SubmissionApiClient("https://data.example.org", "refresh-token")
        api.fetch_submission("first")
        api.fetch_submission("second")

    assert mocked_request.call_count == 3
    assert mocked_request.call_args_list[1].kwargs["headers"]["Authorization"].startswith("Bearer ")
    assert mocked_request.call_args_list[2].kwargs["headers"]["Authorization"].startswith("Bearer ")


def test_api_client_refreshes_access_token_before_expiry() -> None:
    with (
        patch(
            REQUEST,
            side_effect=[
                _response({"access_token": "first-token"}),
                _response({"id": "first", "study_form": {}}),
                _response({"access_token": "second-token"}),
                _response({"id": "second", "study_form": {}}),
            ],
        ) as mocked_request,
        patch.object(
            submission_api.time,
            "monotonic",
            side_effect=[100.0, 100.0 + 24 * 60 * 60 - 5 * 60, 200.0],
        ),
    ):
        api = SubmissionApiClient("https://data.example.org", "refresh-token")
        api.fetch_submission("first")
        api.fetch_submission("second")

    assert mocked_request.call_count == 4
    assert mocked_request.call_args_list[2].args == (
        "POST",
        "https://data.example.org/auth/refresh",
    )

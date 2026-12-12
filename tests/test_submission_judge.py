"""Tests for the authenticated submission LLM-judge evaluation helpers."""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests
from nmdc_metadata_suggestor_ai_tool.models.llm_output import LLMOutput, MetadataFieldSuggestion

from nmdc_ai_eval.llm_judge import (
    SubmissionApiClient,
    build_judge_json_schema,
    build_judge_system_prompt,
    evaluate_case,
    load_rubric,
    parse_judge_response,
    resolve_suggestor_provider,
)
from nmdc_ai_eval.llm_judge.output_model import JudgeOutput
from nmdc_ai_eval.submission_curation import CuratedCase, curate, save_cases, withhold_env_triad
from tests.portal_snapshot import PERSONAL_DETAILS, SUBMISSION_ID, snapshot

RUBRIC = {
    "metrics": [
        {
            "name": "accuracy",
            "description": "Whether the value is correct and supported.",
            "score_anchors": {
                1: "Wrong.",
                2: "Partly wrong.",
                3: "Mostly correct.",
                4: "Correct.",
            },
        },
        {
            "name": "factuality",
            "description": "Whether claims are factually supported.",
            "score_anchors": {1: "Fabricated.", 2: "Unclear.", 3: "Mostly supported.", 4: "Supported."},
        },
        {
            "name": "relevancy",
            "description": "Whether the slot is relevant.",
            "score_anchors": {1: "Irrelevant.", 2: "Weak.", 3: "Mostly relevant.", 4: "Relevant."},
        },
        {
            "name": "completeness",
            "description": "Whether supported information is captured.",
            "null_when": "The suggestion is an abstention.",
            "score_anchors": {1: "Incomplete.", 2: "Partly complete.", 3: "Mostly complete.", 4: "Complete."},
        },
        {
            "name": "coherence",
            "description": "Whether the reasoning supports the value.",
            "score_anchors": {1: "Incoherent.", 2: "Weak.", 3: "Mostly coherent.", 4: "Coherent."},
        },
    ],
    "critical_flags": [
        "confident_wrong_value",
        "fabricated_evidence",
        "fabricated_ontology",
        "value_reason_mismatch",
        "unflagged_input_conflict",
        "invalid_inference",
    ],
}


def _judge_suggestion(
    index: int = 0,
    sample_id: str | None = None,
    field_name: str = "env_medium",
    suggestion_type: str = "new_value",
    completeness: int | None = 3,
) -> dict[str, Any]:
    return {
        "index": index,
        "sample_id": sample_id,
        "field_name": field_name,
        "suggestion_type": suggestion_type,
        "evidence_check": "verified",
        "reasoning": "The value is supported by the provided sample record.",
        "scores": {
            "accuracy": 4,
            "factuality": 4,
            "relevancy": 4,
            "completeness": completeness,
            "coherence": 4,
        },
        "critical_flags": [],
        "suggested_correction": None,
    }


def _judge_payload(*suggestions: dict[str, Any]) -> dict[str, Any]:
    return {
        "suggestions": list(suggestions) if suggestions else [_judge_suggestion()],
        "missed_supported_slots": [],
        "input_data_issues": [],
        "summary": "The suggestion is well supported. No major failure pattern was identified.",
    }


def _response(payload: object) -> MagicMock:
    response = MagicMock(status_code=200)
    response.json.return_value = payload
    response.text = json.dumps(payload)
    return response


def test_fetch_submission_exchanges_refresh_token_then_uses_access_token() -> None:
    with patch(
        "nmdc_ai_eval.llm_judge.submission_api.requests.request",
        side_effect=[
            _response({"access_token": "access-token"}),
            _response({"id": "nmdc:sub-1", "metadata_submission": {}}),
        ],
    ) as mocked_request:
        api = SubmissionApiClient("https://data.example.org/", "refresh-token")
        submission = api.fetch_submission("nmdc:sub-1")

    assert submission == {"id": "nmdc:sub-1", "metadata_submission": {}}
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


def test_fetch_submission_normalizes_direct_api_shape_for_suggestor() -> None:
    direct_submission = {
        "id": "submission-1",
        "study_form": {"studyName": "Test study", "description": "Soil samples"},
        "sample_sets": [
            {"templates": ["soil", "water"]},
            {"templates": ["soil"]},
        ],
    }
    with patch(
        "nmdc_ai_eval.llm_judge.submission_api.requests.request",
        side_effect=[
            _response({"access_token": "access-token"}),
            _response(direct_submission),
        ],
    ):
        submission = SubmissionApiClient(
            "https://data.example.org",
            "refresh-token",
        ).fetch_submission("submission-1")

    assert submission["id"] == "submission-1"
    assert submission["metadata_submission"] == {
        "studyForm": {"studyName": "Test study", "description": "Soil samples"},
        "multiOmicsForm": {},
        "packageName": ["soil", "water"],
    }


def test_fetch_submission_collects_sample_set_data() -> None:
    direct_submission = {
        "study_form": {"studyName": "Test study"},
        "sample_sets": [{"id": "set/1", "templates": ["soil"]}],
    }
    sample_set = {"sample_data": {"data": {"soil_data": [{"samp_name": "sample-a"}]}}}
    with patch(
        "nmdc_ai_eval.llm_judge.submission_api.requests.request",
        side_effect=[
            _response({"access_token": "access-token"}),
            _response(direct_submission),
            _response(sample_set),
        ],
    ) as mocked_request:
        submission = SubmissionApiClient(
            "https://data.example.org",
            "refresh-token",
        ).fetch_submission("submission-1")

    assert submission["metadata_submission"]["sampleData"] == {
        "soil_data": [{"samp_name": "sample-a"}],
    }
    sample_set_request = mocked_request.call_args_list[2]
    assert sample_set_request.args == (
        "GET",
        "https://data.example.org/api/metadata_submission/sample_set/set%2F1",
    )
    assert sample_set_request.kwargs["headers"]["Authorization"].startswith("Bearer ")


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
        patch("nmdc_ai_eval.llm_judge.submission_api.requests.request", side_effect=error),
        pytest.raises(RuntimeError, match=r'HTTP 403\. Response body: \{"detail":"Invalid refresh-token"\}'),
    ):
        api.fetch_submission("submission-1")


def test_api_client_truncates_long_http_error_body() -> None:
    response = MagicMock(status_code=403, text="x" * 2000)
    error = requests.HTTPError("Denied", response=response)
    with (
        patch("nmdc_ai_eval.llm_judge.submission_api.requests.request", side_effect=error),
        pytest.raises(RuntimeError, match=r"\.\.\. \[truncated\]"),
    ):
        SubmissionApiClient("https://data.example.org", "refresh-token").fetch_submission("id")


def test_api_client_rejects_refresh_response_without_access_token() -> None:
    with patch("nmdc_ai_eval.llm_judge.submission_api.requests.request", return_value=_response({})):
        api = SubmissionApiClient("https://data.example.org", "refresh-token")
        with pytest.raises(ValueError, match="did not contain an access token"):
            api.fetch_submission("submission-1")


def test_api_client_rejects_submission_without_metadata_document() -> None:
    with patch(
        "nmdc_ai_eval.llm_judge.submission_api.requests.request",
        side_effect=[_response({"access_token": "access-token"}), _response({"id": "submission-1"})],
    ):
        api = SubmissionApiClient("https://data.example.org", "refresh-token")
        with pytest.raises(ValueError, match="metadata_submission object"):
            api.fetch_submission("submission-1")


def test_api_client_debug_logs_response_and_redacts_known_credentials(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch(
        "nmdc_ai_eval.llm_judge.submission_api.requests.request",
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


def test_api_client_debug_logs_response_shape_on_invalid_submission(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch(
        "nmdc_ai_eval.llm_judge.submission_api.requests.request",
        side_effect=[
            _response({"access_token": "access-token"}),
            _response({"id": "submission-1", "error": "not found"}),
        ],
    ):
        api = SubmissionApiClient("https://data.example.org", "refresh-token", debug=True)
        with pytest.raises(ValueError, match="metadata_submission object"):
            api.fetch_submission("submission-1")

    output = capsys.readouterr().err
    assert '"error": "not found"' in output
    assert "top-level keys: error, id" in output


def test_api_client_reuses_access_token_until_near_expiry() -> None:
    with patch(
        "nmdc_ai_eval.llm_judge.submission_api.requests.request",
        side_effect=[
            _response({"access_token": "access-token"}),
            _response({"id": "first", "metadata_submission": {}}),
            _response({"id": "second", "metadata_submission": {}}),
        ],
    ) as mocked_request:
        api = SubmissionApiClient("https://data.example.org", "refresh-token")
        api.fetch_submission("first")
        api.fetch_submission("second")

    assert mocked_request.call_count == 3
    assert mocked_request.call_args_list[1].kwargs["headers"]["Authorization"].startswith("Bearer ")
    assert mocked_request.call_args_list[2].kwargs["headers"]["Authorization"].startswith("Bearer ")


def test_api_client_refreshes_access_token_before_expiry() -> None:
    from nmdc_ai_eval.llm_judge import submission_api

    with (
        patch(
            "nmdc_ai_eval.llm_judge.submission_api.requests.request",
            side_effect=[
                _response({"access_token": "first-token"}),
                _response({"id": "first", "metadata_submission": {}}),
                _response({"access_token": "second-token"}),
                _response({"id": "second", "metadata_submission": {}}),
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


def test_checked_in_expert_rubric_is_valid() -> None:
    rubric_path = Path(__file__).parents[1] / "datasets" / "llm-judge" / "judge-rubric.yaml"
    rubric = load_rubric(str(rubric_path))
    prompt = build_judge_system_prompt(rubric)
    assert [metric["name"] for metric in rubric["metrics"]] == [
        "accuracy",
        "factuality",
        "relevancy",
        "completeness",
        "coherence",
    ]
    assert set(rubric["grading_scale"]) == {1, 2, 3, 4}
    assert rubric["metrics"][3]["null_when"] == "The suggestion is an abstention."
    assert "supplied submission materials, suggestor output, and this rubric" in rubric["ground_rules"][0]
    assert "You are an expert NMDC metadata curator" in prompt
    assert "supplied submission materials, suggestor output, and this rubric" in prompt


def test_load_rubric_rejects_missing_score_anchor(tmp_path) -> None:
    rubric_file = tmp_path / "rubric.yaml"
    rubric_file.write_text(
        """metrics:
  - name: quality
    description: response quality
    score_anchors:
      1: low
      2: medium
      3: high
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="anchors 1, 2, 3, and 4"):
        load_rubric(str(rubric_file))


@pytest.mark.parametrize(
    ("rubric_text", "message"),
    [
        ("metrics: []\n", "non-empty 'metrics' list"),
        ("metrics: [invalid]\n", "metric that is not an object"),
        (
            """metrics:
  - name: quality
    description: " "
    score_anchors: {1: low, 2: fair, 3: good, 4: great}
""",
            "must have a description",
        ),
        (
            """metrics:
  - name: quality
    description: response quality
    score_anchors: {1: " ", 2: fair, 3: good, 4: great}
""",
            "empty score anchor",
        ),
    ],
)
def test_load_rubric_rejects_incomplete_configuration(tmp_path, rubric_text: str, message: str) -> None:
    rubric_file = tmp_path / "rubric.yaml"
    rubric_file.write_text(rubric_text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_rubric(str(rubric_file))


def test_load_rubric_rejects_duplicate_metric_names(tmp_path) -> None:
    rubric_file = tmp_path / "rubric.yaml"
    rubric_file.write_text(
        """metrics:
  - name: quality
    description: first
    score_anchors: {1: low, 2: fair, 3: good, 4: great}
  - name: quality
    description: second
    score_anchors: {1: low, 2: fair, 3: good, 4: great}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate metric name"):
        load_rubric(str(rubric_file))


def test_load_rubric_rejects_metrics_not_supported_by_output_model(tmp_path) -> None:
    rubric_file = tmp_path / "rubric.yaml"
    rubric_file.write_text(
        """metrics:
  - name: quality
    description: Overall quality.
    score_anchors: {1: poor, 2: fair, 3: good, 4: great}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must match the fixed JudgeOutput model"):
        load_rubric(str(rubric_file))


def test_parse_judge_response_validates_pi_output_and_averages_suggestion_scores() -> None:
    payload = _judge_payload(
        _judge_suggestion(index=0, field_name="env_medium", completeness=3),
        _judge_suggestion(index=1, field_name="env_local_scale", completeness=2),
    )
    response = json.dumps(payload)

    parsed = parse_judge_response(response, RUBRIC)

    assert parsed["suggestions"] == payload["suggestions"]
    assert parsed["summary"] == payload["summary"]
    assert parsed["mean_score"] == 3.7


def test_parse_judge_response_excludes_abstention_completeness_from_mean() -> None:
    payload = _judge_payload(_judge_suggestion(suggestion_type="abstained", completeness=None))

    parsed = parse_judge_response(json.dumps(payload), RUBRIC)

    assert parsed["suggestions"][0]["scores"]["completeness"] is None
    assert parsed["mean_score"] == 4.0


def test_parse_judge_response_rejects_malformed_json() -> None:
    payload = json.dumps(_judge_payload())
    payload = payload[:-1] + ",}"

    with pytest.raises(ValueError, match="not valid JSON"):
        parse_judge_response(payload, RUBRIC)


def test_parse_judge_response_rejects_boolean_evidence_check() -> None:
    suggestion = _judge_suggestion()
    suggestion["evidence_check"] = True

    with pytest.raises(ValueError, match="output model"):
        parse_judge_response(json.dumps(_judge_payload(suggestion)), RUBRIC)


def test_parse_judge_response_rejects_object_input_data_issue() -> None:
    payload = _judge_payload()
    payload["input_data_issues"] = [{"field_name": "lat_lon", "issue": "Invalid coordinates"}]

    with pytest.raises(ValueError, match="output model"):
        parse_judge_response(json.dumps(payload), RUBRIC)


def test_parse_judge_response_rejects_incomplete_or_unexpected_suggestion_indexes() -> None:
    payload = _judge_payload(_judge_suggestion(index=1))
    expected = [{"field_name": "env_medium", "id": None}, {"field_name": "env_local_scale", "id": None}]

    with pytest.raises(ValueError, match="coverage mismatch"):
        parse_judge_response(json.dumps(payload), RUBRIC, expected_suggestions=expected)


def test_parse_judge_response_rejects_duplicate_suggestion_indexes() -> None:
    payload = _judge_payload(_judge_suggestion(), _judge_suggestion())

    with pytest.raises(ValueError, match="more than once"):
        parse_judge_response(json.dumps(payload), RUBRIC)


def test_parse_judge_response_rejects_mismatched_suggestion_identity() -> None:
    payload = _judge_payload(_judge_suggestion(field_name="wrong_field"))

    with pytest.raises(ValueError, match="field_name does not match"):
        parse_judge_response(
            json.dumps(payload),
            RUBRIC,
            expected_suggestions=[{"field_name": "env_medium", "id": None}],
        )


def test_parse_judge_response_rejects_mismatched_sample_id() -> None:
    payload = _judge_payload(_judge_suggestion(sample_id="wrong-sample"))

    with pytest.raises(ValueError, match="sample_id does not match"):
        parse_judge_response(
            json.dumps(payload),
            RUBRIC,
            expected_suggestions=[{"field_name": "env_medium", "id": "sample-1"}],
        )


@pytest.mark.parametrize(
    ("suggestion_type", "completeness"),
    [("new_value", None), ("abstained", 3)],
)
def test_parse_judge_response_enforces_abstention_completeness(
    suggestion_type: str,
    completeness: int | None,
) -> None:
    payload = _judge_payload(_judge_suggestion(suggestion_type=suggestion_type, completeness=completeness))

    with pytest.raises(ValueError, match="completeness"):
        parse_judge_response(json.dumps(payload), RUBRIC)


def test_parse_judge_response_rejects_unknown_critical_flags() -> None:
    suggestion = _judge_suggestion()
    suggestion["critical_flags"] = ["not_a_real_flag"]

    with pytest.raises(ValueError, match="unsupported critical flags"):
        parse_judge_response(json.dumps(_judge_payload(suggestion)), RUBRIC)


def test_parse_judge_response_rejects_out_of_range_scores() -> None:
    suggestion = _judge_suggestion()
    suggestion["scores"]["accuracy"] = 5

    with pytest.raises(ValueError, match="output model"):
        parse_judge_response(json.dumps(_judge_payload(suggestion)), RUBRIC)


@pytest.mark.parametrize(
    "judge_text",
    [
        "not json",
        "```json\n{}\n```",
        "{}",
    ],
)
def test_parse_judge_response_rejects_noncontract_responses(judge_text: str) -> None:
    with pytest.raises(ValueError):
        parse_judge_response(judge_text, RUBRIC)


def test_judge_prompt_uses_pi_output_contract_and_configured_rubric() -> None:
    prompt = build_judge_system_prompt(RUBRIC)
    assert '"name": "accuracy"' in prompt
    assert "completeness" in prompt
    assert "Include suggestion_scores as one entry per suggestion" not in prompt
    assert build_judge_json_schema(RUBRIC) == JudgeOutput.model_json_schema()


def test_judge_rejects_rubric_that_does_not_match_fixed_output_model() -> None:
    rubric = {**RUBRIC, "metrics": [metric for metric in RUBRIC["metrics"] if metric["name"] != "accuracy"]}

    with pytest.raises(ValueError, match="must match the fixed JudgeOutput model"):
        build_judge_system_prompt(rubric)


def test_checked_in_rubric_uses_pi_output_contract() -> None:
    rubric = load_rubric(str(Path(__file__).parents[1] / "datasets" / "llm-judge" / "judge-rubric.yaml"))
    output_format = rubric["judge_output"]["format"]
    prompt = build_judge_system_prompt(rubric)

    assert "exactly one" in output_format
    assert "reasoning" in output_format
    assert "scores object" in output_format
    assert "suggestion_scores" in output_format
    assert "Do not use the legacy" in output_format
    assert "exactly one" in prompt
    assert "missed_supported_slots" in prompt


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({"VERTEX_PROJECT_ID": "project"}, "gcp"),
        ({"AI_INCUBATOR_KEY": "key", "AI_INCUBATOR_BASE_URL": "url"}, "pnnl"),
        ({"CBORG_API_KEY": "key", "CBORG_BASE_URL": "url"}, "cborg"),
    ],
)
def test_resolve_suggestor_provider_auto_detects_single_provider(
    environment: dict[str, str],
    expected: str,
) -> None:
    assert resolve_suggestor_provider("auto", environment) == expected


def test_resolve_suggestor_provider_requires_explicit_choice_when_ambiguous() -> None:
    with pytest.raises(ValueError, match="Multiple suggestor providers"):
        resolve_suggestor_provider(
            "auto",
            {
                "VERTEX_PROJECT_ID": "project",
                "AI_INCUBATOR_KEY": "key",
                "AI_INCUBATOR_BASE_URL": "url",
            },
        )


def test_resolve_suggestor_provider_requires_configuration() -> None:
    with pytest.raises(ValueError, match="Could not auto-detect"):
        resolve_suggestor_provider("auto", {})


def test_resolve_suggestor_provider_accepts_explicit_provider() -> None:
    assert resolve_suggestor_provider("cborg", {}) == "cborg"


def test_cborg_client_uses_repository_api_key_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nmdc_ai_eval import llm_judge

    monkeypatch.delenv("CBORG_KEY", raising=False)
    monkeypatch.setenv("CBORG_API_KEY", "test-key")
    client = object()

    def make_client(**_kwargs: Any) -> object:
        assert os.environ["CBORG_KEY"] == "test-key"
        return client

    with patch.object(llm_judge, "LLMClient", side_effect=make_client) as client_type:
        assert llm_judge._create_suggestor_client("cborg", "test-model") is client

    client_type.assert_called_once_with(access_provider="cborg", model="test-model")
    assert "CBORG_KEY" not in os.environ


def _soil_case() -> CuratedCase:
    """The soil tab of the made-up snapshot: two rows, with an env triad and a GOLD path entered."""
    soil, _water = curate(snapshot())
    return soil


def _judged(case: CuratedCase, supports_schema: bool = False) -> SimpleNamespace:
    """Run ``evaluate_case`` with stand-ins for both pipelines and the judge; return what each was given.

    ``autospec`` gives each pipeline stand-in the installed suggestor's signature, so a release
    that changes what a pipeline takes fails here instead of on a paid run.
    """
    recommended = LLMOutput(metadata_fields=[MetadataFieldSuggestion(field_name="ph", reason="'field plots'")])
    triad = LLMOutput(
        metadata_fields=[
            MetadataFieldSuggestion(id="0", field_name="env_medium", reason="soil plots", value="soil [ENVO:00001998]")
        ]
    )
    judge_payload = _judge_payload(
        _judge_suggestion(index=0, field_name="ph"),
        _judge_suggestion(index=1, sample_id="0", field_name="env_medium"),
    )
    judge_model = MagicMock()
    judge_model.supports_schema = supports_schema
    judge_model.prompt.return_value = SimpleNamespace(text=lambda: json.dumps(judge_payload))
    suggestor_client = SimpleNamespace(access_provider="pnnl", model="test-model")
    client_type = MagicMock(return_value=suggestor_client)

    with (
        patch(
            "nmdc_ai_eval.llm_judge.run_recommendation_pipeline", autospec=True, return_value=recommended
        ) as recommendation_pipeline,
        patch(
            "nmdc_ai_eval.llm_judge.get_env_triad_recommendation", autospec=True, return_value=triad
        ) as triad_pipeline,
        patch("nmdc_ai_eval.llm_judge.LLMClient", client_type),
    ):
        result = evaluate_case(
            case=case,
            suggestor_provider="pnnl",
            suggestor_model="test-model",
            judge_model=judge_model,
            judge_model_name="gpt-4o-mini",
            rubric=RUBRIC,
        )

    return SimpleNamespace(
        result=result,
        client_type=client_type,
        suggestor_client=suggestor_client,
        recommendation_pipeline=recommendation_pipeline,
        triad_pipeline=triad_pipeline,
        judge_model=judge_model,
        # The triad's suggestions are added to the recommendation pipeline's output.
        suggestor_response=recommended.model_dump(mode="json"),
    )


@pytest.mark.parametrize("supports_schema", [False, True])
def test_evaluate_case_runs_both_production_pipelines_and_judge(supports_schema: bool) -> None:
    case = _soil_case()
    view = case.view(withhold_env_triad)

    judged = _judged(case, supports_schema)

    judged.client_type.assert_called_once_with(access_provider="pnnl", model="test-model")
    judged.recommendation_pipeline.assert_called_once_with(
        submission_object=view.submission,
        sample_set_object=view.sample_set,
        llm_client=judged.suggestor_client,
        interface_name="SoilInterface",
    )
    judged.triad_pipeline.assert_called_once_with(
        llm_client=judged.suggestor_client,
        submission_object=view.submission,
        sample_set_object=view.sample_set,
        interface_names=["SoilInterface"],
    )
    judge_model = judged.judge_model
    judge_model.prompt.assert_called_once()
    judge_input = json.loads(judge_model.prompt.call_args.args[0])
    assert judge_input == {
        "submission": view.submission,
        "sample_set": view.sample_set,
        "suggestor_response": judged.suggestor_response,
        "judge_task": {
            "suggestion_count": 2,
            "required_suggestion_indexes": [0, 1],
            "suggestions_to_grade": [
                {"index": 0, "field_name": "ph", "sample_id": None},
                {"index": 1, "field_name": "env_medium", "sample_id": "0"},
            ],
        },
    }
    result = judged.result
    assert result["case_id"] == case.case_id
    assert result["submission_id"] == SUBMISSION_ID
    assert result["mean_score"] == 3.8
    assert [item["field_name"] for item in result["suggestions"]] == ["ph", "env_medium"]
    assert result["summary"] == "The suggestion is well supported. No major failure pattern was identified."
    assert result["suggestor_provider"] == "pnnl"
    assert result["suggestor_model"] == "test-model"
    assert result["suggestor_response"] == judged.suggestor_response
    assert judge_model.prompt.call_args.kwargs["max_tokens"] == 100_000
    if supports_schema:
        assert judge_model.prompt.call_args.kwargs["schema"] is JudgeOutput
    else:
        assert "schema" not in judge_model.prompt.call_args.kwargs


def test_neither_the_suggestor_nor_the_judge_is_shown_the_entered_triad_or_who_submitted() -> None:
    """The suggestor is graded on the env triad, so it must not be handed the submitter's.

    The judge gets what the suggestor got. Names, emails and ORCID iDs reach neither model.
    """
    judged = _judged(_soil_case())

    shown = [judged.judge_model.prompt.call_args.args[0]]
    for pipeline in (judged.recommendation_pipeline, judged.triad_pipeline):
        given = pipeline.call_args.kwargs
        shown.append(json.dumps([given["submission_object"], given["sample_set_object"]]))

    for text in shown:
        # The triad of both rows, and the GOLD path that gives it away.
        for entered in ("ENVO:01000221", "ENVO:00000114", "ENVO:00005749", "ENVO:00000446", "Terrestrial"):
            assert entered not in text
        for detail in PERSONAL_DETAILS:
            assert detail not in text
        # What a triad is suggested from stays: the study, and the rest of each row.
        assert "Nitrogen fertilizer" in text
        assert "USA: Michigan, Delton" in text


def _load_runner() -> ModuleType:
    runner_path = Path(__file__).parents[1] / "datasets" / "llm-judge" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("llm-judge_runner", runner_path)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    return runner


@pytest.mark.parametrize(
    ("version_args", "expected_version"),
    [
        ([], "00"),
        (["--version", "3"], "03"),
    ],
)
def test_runner_scores_each_curated_case_with_a_distinct_judge_model(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    version_args: list[str],
    expected_version: str,
) -> None:
    runner = _load_runner()
    curated_dir = tmp_path / "cases"
    curated_dir.mkdir()
    save_cases(curate(snapshot()), curated_dir / f"{SUBMISSION_ID}.json")
    output_dir = tmp_path / "results"

    first_judge = object()
    second_judge = object()
    evaluate = MagicMock(
        side_effect=[
            {
                "mean_score": 4,
                "suggestor_response": {"metadata_fields": [{"field_name": "ph"}, {"field_name": "env_medium"}]},
            },
            {"mean_score": 3, "suggestor_response": {"metadata_fields": [{"field_name": "ph"}]}},
        ]
    )
    monkeypatch.setattr(runner, "load_dotenv", lambda: None)
    monkeypatch.setattr(runner, "load_rubric", lambda _path: RUBRIC)
    monkeypatch.setattr(runner, "evaluate_case", evaluate)
    monkeypatch.setattr(runner.llm, "get_model", MagicMock(side_effect=[first_judge, second_judge]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_eval.py",
            "--suggestor-provider",
            "pnnl",
            "--curated-dir",
            str(curated_dir),
            "--output-dir",
            str(output_dir),
            *version_args,
        ],
    )

    runner.main()

    assert runner.llm.get_model.call_args_list == [
        (("gpt-5.2",),),
        (("gpt-5.2",),),
    ]
    # One case per environmental tab of the made-up submission.
    assert [call.kwargs["case"].sample_data_slot for call in evaluate.call_args_list] == ["soil_data", "water_data"]
    assert evaluate.call_args_list[0].kwargs["judge_model"] is first_judge
    assert evaluate.call_args_list[1].kwargs["judge_model"] is second_judge
    assert evaluate.call_args_list[0].kwargs["suggestor_provider"] == "pnnl"
    assert evaluate.call_args_list[0].kwargs["suggestor_model"] is None
    # A case the suggestor returned no env triad for is visible in the run's output.
    printed = capsys.readouterr().out
    assert "soil_data: mean judge score 4/4 (suggestions: 2, for the env triad: 1)" in printed
    assert "water_data: mean judge score 3/4 (suggestions: 1, for the env triad: 0)" in printed
    result_files = list((output_dir / expected_version).glob("results-*.json"))
    assert len(result_files) == 1


def test_runner_says_to_curate_first_when_there_are_no_cases(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = _load_runner()
    monkeypatch.setattr(runner, "load_dotenv", lambda: None)
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--suggestor-provider", "pnnl", "--curated-dir", str(tmp_path)])

    with pytest.raises(SystemExit):
        runner.main()

    assert "Run `just curate-submissions` first" in capsys.readouterr().err

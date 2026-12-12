"""Run the NMDC submission suggestor on curated cases and score its output with an LLM judge."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

from nmdc_metadata_suggestor_ai_tool.env_triad_recommendation import (
    get_env_triad_recommendation,
)
from nmdc_metadata_suggestor_ai_tool.llm_client import LLMClient
from nmdc_metadata_suggestor_ai_tool.recommendation_pipeline import (
    run_recommendation_pipeline,
)

from nmdc_ai_eval.llm_judge.judge_response import (
    build_judge_json_schema,
    build_judge_system_prompt,
    load_rubric,
    parse_judge_response,
)
from nmdc_ai_eval.llm_judge.output_model import JudgeOutput
from nmdc_ai_eval.llm_judge.submission_api import SubmissionApiClient
from nmdc_ai_eval.submission_curation import CaseView, CuratedCase, withhold_env_triad

JUDGE_MAX_OUTPUT_TOKENS = 100_000

__all__ = [
    "SubmissionApiClient",
    "build_judge_json_schema",
    "build_judge_system_prompt",
    "evaluate_case",
    "load_rubric",
    "parse_judge_response",
    "resolve_suggestor_provider",
]


def resolve_suggestor_provider(
    provider: str,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Validate a provider name or infer the sole configured provider."""
    if provider not in {"auto", "gcp", "pnnl", "cborg"}:
        raise ValueError("Suggestor provider must be one of: auto, gcp, pnnl, cborg.")
    if provider != "auto":
        return provider

    env = os.environ if environ is None else environ
    configured = [
        name
        for name, enabled in (
            ("gcp", bool(env.get("VERTEX_PROJECT_ID") or env.get("GOOGLE_APPLICATION_CREDENTIALS"))),
            ("pnnl", bool(env.get("AI_INCUBATOR_KEY") and env.get("AI_INCUBATOR_BASE_URL"))),
            ("cborg", bool((env.get("CBORG_KEY") or env.get("CBORG_API_KEY")) and env.get("CBORG_BASE_URL"))),
        )
        if enabled
    ]
    if len(configured) == 1:
        return configured[0]
    if len(configured) > 1:
        choices = ", ".join(configured)
        raise ValueError(
            f"Multiple suggestor providers are configured ({choices}); pass --suggestor-provider to select one."
        )
    raise ValueError(
        "Could not auto-detect a suggestor provider. Configure Vertex "
        "(VERTEX_PROJECT_ID or GOOGLE_APPLICATION_CREDENTIALS), PNNL "
        "(AI_INCUBATOR_KEY and AI_INCUBATOR_BASE_URL), or CBORG "
        "(CBORG_API_KEY and CBORG_BASE_URL), or pass --suggestor-provider."
    )


def _create_suggestor_client(provider: str, model: str | None) -> LLMClient:
    """Create the suggestor client, temporarily adapting the CBORG key name if needed."""
    # If the provider isn't CBORG then we can just plug the params in
    if provider != "cborg":
        return LLMClient(access_provider=provider, model=model)

    key_name = "CBORG_KEY"
    had_key = key_name in os.environ
    original_key = os.environ.get(key_name)
    api_key = os.environ.get("CBORG_API_KEY")
    if original_key or not api_key:
        return LLMClient(access_provider=provider, model=model)

    os.environ[key_name] = api_key
    try:
        return LLMClient(access_provider=provider, model=model)
    finally:
        if had_key:
            os.environ[key_name] = original_key or ""
        else:
            os.environ.pop(key_name, None)


def _run_suggestor(view: CaseView, interface: str, suggestor: LLMClient) -> Any:
    """Run both production pipelines on one case and add the environmental-triad fields."""
    suggestion = run_recommendation_pipeline(
        submission_object=view.submission,
        sample_set_object=view.sample_set,
        llm_client=suggestor,
        interface_name=interface,
    )
    triad = get_env_triad_recommendation(
        llm_client=suggestor,
        submission_object=view.submission,
        sample_set_object=view.sample_set,
        interface_names=[interface],
    )
    suggestion.metadata_fields.extend(triad.metadata_fields)
    return suggestion


def _build_judge_input(
    view: CaseView,
    suggestion_data: dict[str, Any],
    suggestions: list[dict[str, Any]],
) -> str:
    """Serialize what the suggestor was given, its output, and required suggestion identities."""
    task = {
        "suggestion_count": len(suggestions),
        "required_suggestion_indexes": list(range(len(suggestions))),
        "suggestions_to_grade": [
            {
                "index": index,
                "field_name": item.get("field_name"),
                "sample_id": item.get("id"),
            }
            for index, item in enumerate(suggestions)
        ],
    }
    return json.dumps(
        {
            "submission": view.submission,
            "sample_set": view.sample_set,
            "suggestor_response": suggestion_data,
            "judge_task": task,
        },
        ensure_ascii=False,
        indent=2,
    )


def evaluate_case(
    case: CuratedCase,
    suggestor_provider: str,
    suggestor_model: str | None,
    judge_model: Any,
    judge_model_name: str,
    rubric: dict[str, Any],
) -> dict[str, Any]:
    """Run the suggestor on one curated case, judge each result, and return a serializable report."""
    # The env triad is among the things graded, so the suggestor is not handed the triad the
    # submitter entered. The judge gets the same view: the rubric grades against the submission
    # materials, not against a gold answer.
    view = case.view(withhold_env_triad)
    suggestor = _create_suggestor_client(suggestor_provider, suggestor_model)
    suggestion = _run_suggestor(view, case.interface, suggestor)
    suggestion_data = suggestion.model_dump(mode="json")
    suggestions = suggestion_data.get("metadata_fields")
    if not isinstance(suggestions, list):
        raise ValueError("Suggestor response must contain a metadata_fields list.")

    judge_input = _build_judge_input(view, suggestion_data, suggestions)
    prompt_kwargs: dict[str, Any] = {
        "system": build_judge_system_prompt(rubric),
        "temperature": 0.0,
        "max_tokens": JUDGE_MAX_OUTPUT_TOKENS,
    }
    if getattr(judge_model, "supports_schema", False) is True:
        prompt_kwargs["schema"] = JudgeOutput
    response = judge_model.prompt(judge_input, **prompt_kwargs)
    judged = parse_judge_response(response.text(), rubric, expected_suggestions=suggestions)

    return {
        "case_id": case.case_id,
        "submission_id": case.submission_id,
        "suggestor_provider": suggestor.access_provider,
        "suggestor_model": suggestor.model,
        "judge_model": judge_model_name,
        "suggestor_response": suggestion_data,
        **judged,
    }

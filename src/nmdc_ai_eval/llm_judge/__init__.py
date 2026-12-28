"""Run the NMDC submission suggestor and score its output with an LLM judge."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any, Callable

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

JUDGE_MAX_OUTPUT_TOKENS = 100_000


class TokenUsage:
    """Collect token totals by model role; merge submission collectors for run totals."""

    def __init__(self) -> None:
        self._totals: dict[str, dict[str, int | None]] = {
            role: {"input_tokens": 0, "output_tokens": 0} for role in ("suggestor", "judge")
        }

    def record(self, role: str, input_tokens: Any, output_tokens: Any) -> None:
        """Add one call's counts, marking a total unknown if that call omits it."""
        for name, value in (("input_tokens", input_tokens), ("output_tokens", output_tokens)):
            count = _token_count(value)
            current = self._totals[role][name]
            self._totals[role][name] = current + count if count is not None and current is not None else None

    def merge(self, other: TokenUsage) -> None:
        """Add another collector's totals, preserving unknown counts."""
        for role, totals in other._totals.items():
            self.record(role, totals["input_tokens"], totals["output_tokens"])

    def as_dict(self) -> dict[str, dict[str, int | None]]:
        return {role: totals.copy() for role, totals in self._totals.items()}


def _token_count(value: Any) -> int | None:
    """Return an integer token count, excluding booleans and unknown values."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _record_provider_usage(response: Any, usage: TokenUsage) -> None:
    """Record token counts from OpenAI-compatible or Google Gen AI responses."""
    provider_usage = getattr(response, "usage", None)
    if provider_usage is not None:
        usage.record(
            "suggestor",
            getattr(provider_usage, "input_tokens", None),
            getattr(provider_usage, "output_tokens", None),
        )
        return

    provider_usage = getattr(response, "usage_metadata", None)
    usage.record(
        "suggestor",
        getattr(provider_usage, "prompt_token_count", None),
        getattr(provider_usage, "candidates_token_count", None),
    )


class _UsageTrackingCall:
    """Capture usage from a provider call without modifying its response."""

    def __init__(self, call: Callable[..., Any], usage: TokenUsage) -> None:
        self._call = call
        self._usage = usage

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        try:
            response = self._call(*args, **kwargs)
        except Exception:
            self._usage.record("suggestor", None, None)
            raise
        _record_provider_usage(response, self._usage)
        return response


class _UsageTrackingProxy:
    """Proxy one provider endpoint and intercept its model-generation method."""

    def __init__(
        self,
        target: Any,
        usage: TokenUsage,
        endpoint: str | None,
        method: str,
    ) -> None:
        self._target = target
        self._usage = usage
        self._endpoint = endpoint
        self._method = method

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._target, name)
        if name == self._endpoint:
            return _UsageTrackingProxy(value, self._usage, None, self._method)
        if self._endpoint is None and name == self._method:
            return _UsageTrackingCall(value, self._usage)
        return value


__all__ = [
    "SubmissionApiClient",
    "build_judge_json_schema",
    "build_judge_system_prompt",
    "evaluate_submission",
    "load_rubric",
    "load_submission_ids",
    "parse_judge_response",
    "resolve_suggestor_provider",
    "TokenUsage",
]


def load_submission_ids(path: str) -> list[str]:
    """Read submission IDs, ignoring blank lines and comments; reject duplicates."""
    with open(path, encoding="utf-8") as file:
        submission_ids = [line.strip() for line in file if line.strip() and not line.lstrip().startswith("#")]
    if not submission_ids:
        raise ValueError(f"{path} has no submission IDs; add at least one ID before running.")
    if len(set(submission_ids)) != len(submission_ids):
        raise ValueError(f"{path} contains duplicate submission IDs.")
    return submission_ids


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


def _sample_set_packages(sample_set: dict[str, Any]) -> list[str]:
    """Return unique, non-empty package names declared by one sample set."""
    packages = sample_set.get("templates")
    if not isinstance(packages, list):
        sample_environment = sample_set.get("sample_environment_form")
        packages = sample_environment.get("packageName") if isinstance(sample_environment, dict) else None
    if not isinstance(packages, list):
        return []
    return sorted({package for package in packages if isinstance(package, str) and package})


def _submission_sample_records(sample_set: dict[str, Any], package: str | None) -> list[Any]:
    """Return sample-set records for a package, filling missing IDs with row indexes."""
    sample_data = sample_set.get("sample_data")
    if not isinstance(sample_data, dict) or not package:
        return []

    package_data = sample_data.get("data")
    if not isinstance(package_data, dict):
        package_data = sample_data
    records: list[Any] = []
    for candidate in (package, f"{package}_data", package.removesuffix("_data")):
        candidate_records = package_data.get(candidate)
        if isinstance(candidate_records, list):
            records = candidate_records
            break
    return [
        {**record, "id": record.get("id") or str(index)}
        for index, record in enumerate(records)
        if isinstance(record, dict)
    ]


def _run_package_suggestor(
    submission: dict[str, Any],
    sample_set: dict[str, Any],
    suggestor: LLMClient,
    package: str | None,
) -> Any:
    """Run the suggestor for one sample-set package, including env-triad fields."""
    kwargs: dict[str, Any] = {
        "submission_object": submission,
        "sample_set_object": sample_set,
        "llm_client": suggestor,
    }
    if package:
        kwargs["interface_name"] = package
    suggestion = run_recommendation_pipeline(**kwargs)

    records = _submission_sample_records(sample_set, package)
    if records and package:
        triad = get_env_triad_recommendation(
            llm_client=suggestor,
            sample_set_object=sample_set,
            submission_object=submission,
            interface_names=[package],
        )
        suggestion.metadata_fields.extend(triad.metadata_fields)
    return suggestion


def _run_suggestor(
    submission: dict[str, Any],
    suggestor: LLMClient,
    usage: TokenUsage | None = None,
) -> Any:
    """Run suggestor calls, optionally capturing provider token usage."""
    original_client = suggestor.client
    if usage is not None:
        if suggestor.access_provider == "gcp":
            endpoint, method = "models", "generate_content"
        else:
            endpoint, method = "responses", "parse"
        suggestor.client = _UsageTrackingProxy(original_client, usage, endpoint, method)
    try:
        sample_sets = submission.get("sample_sets")
        if not isinstance(sample_sets, list) or not sample_sets:
            sample_sets = [{}]

        suggestions: list[Any] = []
        for sample_set in sample_sets:
            if not isinstance(sample_set, dict):
                raise ValueError("Submission sample_sets must contain only objects.")
            packages: list[str | None] = list(_sample_set_packages(sample_set))
            if not packages:
                packages.append(None)
            suggestions.extend(
                _run_package_suggestor(submission, sample_set, suggestor, package) for package in packages
            )

        primary = suggestions[0]
        for additional in suggestions[1:]:
            primary.metadata_fields.extend(additional.metadata_fields)
        return primary
    finally:
        if usage is not None:
            suggestor.client = original_client


def _build_judge_input(
    submission: dict[str, Any],
    suggestion_data: dict[str, Any],
    suggestions: list[dict[str, Any]],
) -> str:
    """Serialize the submission, suggestor output, and required suggestion identities."""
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
            "submission": submission,
            "suggestor_response": suggestion_data,
            "judge_task": task,
        },
        ensure_ascii=False,
        indent=2,
    )


def evaluate_submission(
    submission_id: str,
    submission: dict[str, Any],
    suggestor_provider: str,
    suggestor_model: str | None,
    judge_model: Any,
    judge_model_name: str,
    rubric: dict[str, Any],
    token_usage: TokenUsage | None = None,
) -> dict[str, Any]:
    """Run the suggestor and judge, including collected token usage in the report."""
    suggestor = _create_suggestor_client(suggestor_provider, suggestor_model)
    suggestion = _run_suggestor(submission, suggestor, token_usage)
    suggestion_data = suggestion.model_dump(mode="json")
    suggestions = suggestion_data.get("metadata_fields")
    if not isinstance(suggestions, list):
        raise ValueError("Suggestor response must contain a metadata_fields list.")

    judge_input = _build_judge_input(submission, suggestion_data, suggestions)
    prompt_kwargs: dict[str, Any] = {
        "system": build_judge_system_prompt(rubric),
        "temperature": 0.0,
        "max_tokens": JUDGE_MAX_OUTPUT_TOKENS,
    }
    if getattr(judge_model, "supports_schema", False) is True:
        prompt_kwargs["schema"] = JudgeOutput
    try:
        response = judge_model.prompt(judge_input, **prompt_kwargs)
    except Exception:
        if token_usage is not None:
            token_usage.record("judge", None, None)
        raise

    try:
        response_text = response.text()
    except Exception:
        if token_usage is not None:
            token_usage.record("judge", None, None)
        raise

    if token_usage is not None:
        usage_reader = getattr(response, "usage", None)
        response_usage = usage_reader() if callable(usage_reader) else None
        token_usage.record(
            "judge",
            getattr(response_usage, "input", None),
            getattr(response_usage, "output", None),
        )
    judged = parse_judge_response(response_text, rubric, expected_suggestions=suggestions)

    result = {
        "submission_id": submission_id,
        "suggestor_provider": suggestor.access_provider,
        "suggestor_model": suggestor.model,
        "judge_model": judge_model_name,
        "suggestor_response": suggestion_data,
        **judged,
    }
    if token_usage is not None:
        result["token_usage"] = token_usage.as_dict()
    return result

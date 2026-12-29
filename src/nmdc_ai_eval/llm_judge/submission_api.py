"""Client for fetching and normalizing NMDC metadata submissions."""

from __future__ import annotations

import json
import sys
import time
from typing import Any, NoReturn, cast
from urllib.parse import quote, urlsplit

import requests

ACCESS_TOKEN_TTL_SECONDS = 24 * 60 * 60
ACCESS_TOKEN_REFRESH_MARGIN_SECONDS = 5 * 60
HTTP_ERROR_BODY_LIMIT = 1000
DEBUG_RESPONSE_BODY_LIMIT = 10_000


class SubmissionApiClient:
    """Fetch authenticated metadata submissions from the NMDC submission API."""

    def __init__(
        self,
        base_url: str,
        refresh_token: str,
        timeout: float = 30.0,
        debug: bool = False,
    ) -> None:
        """Configure the API client and validate credentials and URL."""
        if not refresh_token.strip():
            raise ValueError("A non-empty NMDC API refresh token is required.")
        parsed_url = urlsplit(base_url)
        if parsed_url.scheme != "https" or not parsed_url.netloc:
            raise ValueError("NMDC API base URL must be an absolute HTTPS URL.")

        self.base_url = base_url.rstrip("/")
        self.refresh_token = refresh_token
        self.timeout = timeout
        self.debug = debug
        self.access_token: str | None = None
        self._access_token_expires_at = 0.0
        self._get_response_cache: dict[str, dict[str, Any]] = {}

    def _debug_response(self, method: str, url: str, response: requests.Response) -> None:
        """Print a bounded response diagnostic with token fields and values redacted."""
        if not self.debug:
            return

        try:
            payload: Any = response.json()
            body = json.dumps(payload, ensure_ascii=False, indent=2)
        except requests.JSONDecodeError:
            body = response.text

        for secret in (self.refresh_token, self.access_token):
            if secret:
                body = body.replace(secret, "[REDACTED]")
        if len(body) > DEBUG_RESPONSE_BODY_LIMIT:
            body = body[:DEBUG_RESPONSE_BODY_LIMIT] + "\n... [truncated]"

        endpoint = url.removeprefix(self.base_url)
        print(
            f"[debug] API {method} {endpoint} returned HTTP {response.status_code}:\n{body}",
            file=sys.stderr,
        )

    def _request_json(self, method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        """Send an API request and return an object response, caching GET results."""
        if method == "GET" and url in self._get_response_cache:
            return self._get_response_cache[url]

        headers = kwargs.get("headers")
        # A placeholder lets cached sample-set requests use the current access token.
        if isinstance(headers, dict) and headers.get("Authorization") == "******":
            headers["Authorization"] = f"Bearer {self.access_token or ''}"

        try:
            response = requests.request(method, url, timeout=self.timeout, **kwargs)
            self._debug_response(method, url, response)
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise self._http_error(exc) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"NMDC API request failed: {exc}") from exc

        payload = cast(dict[str, Any], response.json())
        if method == "GET":
            self._get_response_cache[url] = payload
        return payload

    def _http_error(self, error: requests.HTTPError) -> RuntimeError:
        """Format an HTTP failure with a bounded response body."""
        response = error.response
        body = response.text if response is not None else ""
        body = body.strip()
        if len(body) > HTTP_ERROR_BODY_LIMIT:
            body = body[:HTTP_ERROR_BODY_LIMIT] + "... [truncated]"

        status = response.status_code if response is not None else "unknown"
        detail = f" Response body: {body}" if body else ""
        return RuntimeError(f"NMDC API request failed with HTTP {status}.{detail}")

    def refresh_access_token(self) -> str:
        """Exchange the refresh token and record when the access token expires."""
        payload = self._request_json(
            "POST",
            f"{self.base_url}/auth/refresh",
            json={"refresh_token": self.refresh_token},
        )
        token = payload.get("access_token")
        if not isinstance(token, str) or not token.strip():
            raise ValueError("NMDC API refresh response did not contain an access token.")

        self.access_token = token
        self._access_token_expires_at = time.monotonic() + ACCESS_TOKEN_TTL_SECONDS
        return token

    def _get_access_token(self) -> str:
        """Return a valid access token, refreshing shortly before its expiry."""
        refresh_at = self._access_token_expires_at - ACCESS_TOKEN_REFRESH_MARGIN_SECONDS
        if self.access_token is not None and time.monotonic() < refresh_at:
            return self.access_token
        return self.refresh_access_token()

    def fetch_submission(self, submission_id: str) -> dict[str, Any]:
        """Fetch a submission and expand its sample-set summaries for the suggestor."""
        access_token = self._get_access_token()
        url = f"{self.base_url}/api/metadata_submission/{quote(submission_id, safe='')}"
        submission = self._request_json(
            "GET",
            url,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        study_form = submission.get("study_form")
        if not isinstance(study_form, dict):
            self._raise_invalid_submission(submission)
        submission["sample_sets"] = self._fetch_sample_set_objects(submission.get("sample_sets"))
        return submission

    def _fetch_sample_set_objects(
        self,
        sample_sets: Any,
    ) -> list[dict[str, Any]]:
        """Fetch full sample-set objects referenced by the submission response."""
        if not isinstance(sample_sets, list):
            return []

        sample_set_objects = []
        for index, sample_set in enumerate(sample_sets):
            if not isinstance(sample_set, dict):
                raise ValueError(f"Submission sample_sets entry {index} is not an object.")
            sample_set_id = sample_set.get("id")
            if not isinstance(sample_set_id, str):
                raise ValueError(f"Submission sample_sets entry {index} has no string id.")

            sample_set_object = self._request_json(
                "GET",
                f"{self.base_url}/api/metadata_submission/sample_set/{quote(sample_set_id, safe='')}",
                headers={"Authorization": "******"},
            )
            sample_set_objects.append(sample_set_object)
        return sample_set_objects

    def _raise_invalid_submission(self, submission: dict[str, Any]) -> NoReturn:
        """Raise an error when the API response has no dictionary-valued study form."""
        if self.debug:
            response_keys = ", ".join(sorted(submission))
            print(
                "[debug] API response is missing a dictionary-valued "
                f"'study_form' field; top-level keys: {response_keys or '(none)'}.",
                file=sys.stderr,
            )
        raise ValueError("NMDC API response did not contain a study_form object.")

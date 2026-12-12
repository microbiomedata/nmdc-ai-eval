"""Client for fetching NMDC metadata submissions from the submission portal API.

The portal serves one submission in several calls: the submission itself, which holds the study
form and lists its sample sets, then one call per sample set for the sample rows and the forms
that belong to those samples. ``SubmissionApiClient.fetch_snapshot`` makes those calls and returns
the responses as they came. Nothing is reshaped: since suggestor 1.4.0 the pipelines take the
portal's own two objects.

``client_from_env`` reads the credentials from the environment:

    NMDC_DATA_PORTAL_REFRESH_TOKEN   your portal refresh token, shown on your profile page once signed in
    NMDC_DATA_PORTAL_URL             optional; the portal to read from. Defaults to production.

A snapshot holds names, emails, ORCID iDs and shipping addresses, so it stays out of version
control. ``submission_curation`` turns one into something an eval can use.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote, urlsplit

import requests

PRODUCTION_URL = "https://data.microbiomedata.org"
ACCESS_TOKEN_TTL_SECONDS = 24 * 60 * 60
ACCESS_TOKEN_REFRESH_MARGIN_SECONDS = 5 * 60
HTTP_ERROR_BODY_LIMIT = 1000
DEBUG_RESPONSE_BODY_LIMIT = 10_000


class SubmissionApiError(RuntimeError):
    """Raised when the submission API refuses a request or cannot be reached."""


def load_submission_ids(path: Path) -> list[str]:
    """Read submission IDs from a file holding one per line.

    Blank lines and anything after a ``#`` are ignored. A line that is not a UUID is an error
    here, with its line number, instead of a 404 from the portal later.
    """
    submission_ids: list[str] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        text = line.split("#", 1)[0].strip()
        if not text:
            continue
        try:
            submission_id = str(uuid.UUID(text))
        except ValueError:
            raise ValueError(f"{path}:{line_number}: {text!r} is not a UUID") from None
        if submission_id in submission_ids:
            raise ValueError(f"{path}:{line_number}: {submission_id} is listed twice")
        submission_ids.append(submission_id)
    return submission_ids


def client_from_env(load_dotenv_file: bool = True, debug: bool = False) -> SubmissionApiClient:
    """Build a client from the environment, optionally loading a .env first.

    Raises:
        ValueError: when no refresh token is set, or the portal URL is not an HTTPS URL.
    """
    if load_dotenv_file:
        from dotenv import load_dotenv

        load_dotenv()

    refresh_token = os.environ.get("NMDC_DATA_PORTAL_REFRESH_TOKEN")
    if not refresh_token:
        raise ValueError(
            "NMDC_DATA_PORTAL_REFRESH_TOKEN is not set. Copy the refresh token from your profile page on the "
            "submission portal into .env (see .env.example)."
        )
    return SubmissionApiClient(
        base_url=os.environ.get("NMDC_DATA_PORTAL_URL") or PRODUCTION_URL,
        refresh_token=refresh_token,
        debug=debug,
    )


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

        try:
            response = requests.request(method, url, timeout=self.timeout, **kwargs)
            self._debug_response(method, url, response)
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise self._http_error(exc) from exc
        except requests.RequestException as exc:
            raise SubmissionApiError(f"NMDC API request failed: {exc}") from exc

        payload = cast(dict[str, Any], response.json())
        if method == "GET":
            self._get_response_cache[url] = payload
        return payload

    def _http_error(self, error: requests.HTTPError) -> SubmissionApiError:
        """Format an HTTP failure with a bounded response body."""
        response = error.response
        body = response.text if response is not None else ""
        body = body.strip()
        if len(body) > HTTP_ERROR_BODY_LIMIT:
            body = body[:HTTP_ERROR_BODY_LIMIT] + "... [truncated]"

        status = response.status_code if response is not None else "unknown"
        detail = f" Response body: {body}" if body else ""
        return SubmissionApiError(f"NMDC API request failed with HTTP {status}.{detail}")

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

    def _get(self, path: str) -> dict[str, Any]:
        """GET an API path with a valid access token."""
        access_token = self._get_access_token()
        return self._request_json(
            "GET",
            f"{self.base_url}{path}",
            headers={"Authorization": f"Bearer {access_token}"},
        )

    def fetch_submission(self, submission_id: str) -> dict[str, Any]:
        """Fetch a submission record as the API returns it: the study form and a list of its sample sets."""
        return self._get(f"/api/metadata_submission/{quote(submission_id, safe='')}")

    def fetch_sample_set(self, sample_set_id: str) -> dict[str, Any]:
        """Fetch a sample set record as the API returns it: its forms and its sample rows."""
        return self._get(f"/api/metadata_submission/sample_set/{quote(sample_set_id, safe='')}")

    def fetch_snapshot(self, submission_id: str) -> dict[str, Any]:
        """Everything the portal holds for one submission, as it was returned.

        ``submission`` is the submission record and ``sample_sets`` the full record of each
        sample set it lists, in the same order. ``source`` and ``fetched_at`` say where and
        when, because a submission can be edited after it is fetched.
        """
        submission = self.fetch_submission(submission_id)
        sample_sets = [self.fetch_sample_set(str(listed["id"])) for listed in submission["sample_sets"]]
        return {
            "source": self.base_url,
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "submission": submission,
            "sample_sets": sample_sets,
        }

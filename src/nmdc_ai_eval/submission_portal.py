"""Read submissions from the NMDC submission portal API.

Standard library for HTTP and JSON, like ``langfuse_reader``. The portal serves one submission
in several calls: the submission itself, which holds the study form and lists its sample sets,
then one call per sample set for the sample rows and the forms that belong to those samples.
``PortalClient.fetch_snapshot`` makes those calls and returns the responses verbatim.

Credentials come from the environment and are never logged:

    NMDC_DATA_PORTAL_REFRESH_TOKEN   your portal refresh token, shown on your profile page once signed in
    NMDC_DATA_PORTAL_URL             optional; the portal to read from. Defaults to production.

A snapshot holds names, emails, ORCID iDs and shipping addresses, so it stays out of version
control. ``submission_curation`` turns one into something an eval can use.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PRODUCTION_URL = "https://data.microbiomedata.org"
TIMEOUT_SECONDS = 60
# The NMDC APIs turn away requests that carry urllib's default User-Agent.
USER_AGENT = "nmdc-ai-eval"

# What a status code means for someone running a fetch. Response bodies are never echoed.
_HTTP_HINTS = {
    401: "the refresh token was not accepted; copy a current one from your portal profile",
    403: "your portal account cannot read this submission",
    404: "not found on this portal; check the ID, and NMDC_DATA_PORTAL_URL if it lives on dev",
}


class PortalCredentialsMissing(RuntimeError):
    """Raised when no refresh token is present in the environment."""


class PortalRequestFailed(RuntimeError):
    """Raised when the portal refuses a request or cannot be reached."""


@dataclass(frozen=True)
class PortalEndpoint:
    """Which portal to read from, and as whom. Holds a secret; never log it."""

    base_url: str
    refresh_token: str

    def __repr__(self) -> str:
        return f"PortalEndpoint(base_url={self.base_url!r}, refresh_token=<redacted>)"


def endpoint_from_env(load_dotenv_file: bool = True) -> PortalEndpoint:
    """Build an endpoint from the environment, optionally loading a .env first."""
    if load_dotenv_file:
        from dotenv import load_dotenv

        load_dotenv()

    refresh_token = os.environ.get("NMDC_DATA_PORTAL_REFRESH_TOKEN")
    if not refresh_token:
        raise PortalCredentialsMissing(
            "NMDC_DATA_PORTAL_REFRESH_TOKEN is not set. Copy the refresh token from your profile page on the "
            "submission portal into .env (see .env.example)."
        )
    base_url = os.environ.get("NMDC_DATA_PORTAL_URL") or PRODUCTION_URL
    return PortalEndpoint(base_url=base_url.rstrip("/"), refresh_token=refresh_token)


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


def _request_json(url: str, *, headers: dict[str, str], body: dict[str, Any] | None = None) -> Any:
    """POST ``body`` as JSON when there is one, otherwise GET. Return the decoded response."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(  # noqa: S310
        url,
        data=data,
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json", **headers},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        hint = _HTTP_HINTS.get(exc.code, exc.reason)
        raise PortalRequestFailed(f"HTTP {exc.code} from {url}: {hint}") from exc
    except urllib.error.URLError as exc:
        raise PortalRequestFailed(f"Could not reach {url}: {exc.reason}") from exc


class PortalClient:
    """Reads submissions as the portal user the refresh token belongs to."""

    def __init__(self, endpoint: PortalEndpoint) -> None:
        self.endpoint = endpoint
        self._access_token: str | None = None

    def _get(self, path: str) -> Any:
        """GET a portal path, trading the refresh token for an access token on first use.

        An access token lasts a day and a fetch takes seconds, so it is requested once.
        """
        if self._access_token is None:
            reply = _request_json(
                f"{self.endpoint.base_url}/auth/refresh",
                headers={},
                body={"refresh_token": self.endpoint.refresh_token},
            )
            self._access_token = str(reply["access_token"])
        return _request_json(
            f"{self.endpoint.base_url}{path}",
            headers={"Authorization": f"Bearer {self._access_token}"},
        )

    def fetch_snapshot(self, submission_id: str) -> dict[str, Any]:
        """Everything the portal holds for one submission, as it was returned.

        ``submission`` is the submission record and ``sample_sets`` the full record of each
        sample set it lists, in the same order. ``source`` and ``fetched_at`` say where and
        when, because a submission can be edited after it is fetched.
        """
        submission = self._get(f"/api/metadata_submission/{urllib.parse.quote(submission_id, safe='')}")
        sample_sets = [
            self._get(f"/api/metadata_submission/sample_set/{urllib.parse.quote(str(listed['id']), safe='')}")
            for listed in submission["sample_sets"]
        ]
        return {
            "source": self.endpoint.base_url,
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "submission": submission,
            "sample_sets": sample_sets,
        }

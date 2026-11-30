# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HTTP transport to the policy server for the habitat process.

The habitat interpreter is Python 3.9 with numpy and no torch or ``requests``, so this module
uses ``http.client`` only. One connection per call keeps the client free of stale-connection
handling across server restarts; the extra connect costs well under a millisecond on the
local host against a ~0.4 s inference. Errors are split into *unavailable* (nothing answered,
timed out, or the server is still loading), *rejected* (the server refused the request and said
why) and *server error* (the server failed), so a runner can retry the first kind and stop on
the other two.

Command line: ``python -m vlnce_eval.policy.client --url URL health [--quiet]`` prints
``/health`` and exits 0 only when the server is ready, which is what a start script polls for.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import sys
import time
from urllib.parse import urlsplit

DEFAULT_URL: str = "http://127.0.0.1:8765"
DEFAULT_TIMEOUT_S: float = 60.0
DEFAULT_HEALTH_TIMEOUT_S: float = 5.0


class PolicyClientError(RuntimeError):
    """Base class of every error this client raises."""


class PolicyServerUnavailable(PolicyClientError):
    """No answer: connection refused, timed out, or the server is still loading (HTTP 503)."""


class PolicyRequestRejected(PolicyClientError):
    """The server refused the request (HTTP 4xx) and the message says why."""


class PolicyServerError(PolicyClientError):
    """The server failed while handling the request (HTTP 5xx other than 503)."""


def _error_message(status: int, body: bytes) -> str:
    try:
        payload = json.loads(body.decode("utf-8"))
        if isinstance(payload, dict) and "error" in payload:
            return f"HTTP {status}: {payload['error']}"
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    text = body[:200].decode("utf-8", errors="replace")
    return f"HTTP {status}: {text}" if text else f"HTTP {status}"


class PolicyClient:
    """Talk to one policy server.

    Args:
        url: ``http://host:port`` of the server.
        timeout_s: Socket timeout of ``infer`` calls (connect and read).
        health_timeout_s: Socket timeout of ``health`` and ``info`` calls.
    """

    def __init__(
        self,
        url: str = DEFAULT_URL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        health_timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
    ) -> None:
        parts = urlsplit(url)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError(f"url must look like http://host:port, got {url!r}")
        self.url = url.rstrip("/")
        self._host = parts.hostname
        self._port = parts.port or 80
        self.timeout_s = float(timeout_s)
        self.health_timeout_s = float(health_timeout_s)

    # --- transport -------------------------------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None,
        content_type: str | None,
        timeout_s: float,
    ) -> tuple:
        headers = {}
        if body is not None:
            headers["Content-Type"] = content_type
            headers["Content-Length"] = str(len(body))
        connection = http.client.HTTPConnection(self._host, self._port, timeout=timeout_s)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            data = response.read()
            return response.status, response.getheader("Content-Type", ""), data
        except (http.client.HTTPException, OSError) as exc:
            # socket.timeout is an OSError on 3.9 and an alias of TimeoutError later.
            kind = "timed out" if isinstance(exc, socket.timeout) else str(exc)
            raise PolicyServerUnavailable(f"{method} {self.url}{path}: {kind}") from exc
        finally:
            connection.close()

    def _raise_for_status(self, status: int, body: bytes, path: str) -> None:
        if status == 503:
            raise PolicyServerUnavailable(f"{self.url}{path}: {_error_message(status, body)}")
        if 400 <= status < 500:
            raise PolicyRequestRejected(f"{self.url}{path}: {_error_message(status, body)}")
        if status >= 500:
            raise PolicyServerError(f"{self.url}{path}: {_error_message(status, body)}")
        if status != 200:
            raise PolicyClientError(f"{self.url}{path}: unexpected {_error_message(status, body)}")

    def _get_json(self, path: str) -> dict:
        status, _, body = self._request("GET", path, None, None, self.health_timeout_s)
        self._raise_for_status(status, body, path)
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PolicyClientError(f"{self.url}{path}: body is not JSON") from exc
        if not isinstance(payload, dict):
            raise PolicyClientError(f"{self.url}{path}: body is not a JSON object")
        return payload

    # --- endpoints -------------------------------------------------------------------------------

    def health(self) -> dict:
        """``/health`` payload; raises :class:`PolicyServerUnavailable` while the model loads."""
        return self._get_json("/health")

    def wait_until_ready(
        self, timeout_s: float = 900.0, poll_s: float = 2.0, pid: int | None = None
    ) -> dict:
        """Poll ``/health`` until it reports ready; fail early if ``pid`` is no longer alive.

        Raises:
            PolicyServerUnavailable: The server process died or the timeout passed.
        """
        deadline = time.monotonic() + timeout_s
        last_error = "not polled yet"
        while True:
            if pid is not None and not _process_alive(pid):
                raise PolicyServerUnavailable(f"server process {pid} exited before becoming ready")
            try:
                health = self.health()
                if health.get("ready"):
                    return health
                last_error = f"status {health.get('status')!r}"
            except PolicyServerUnavailable as exc:
                last_error = str(exc)
            if time.monotonic() >= deadline:
                raise PolicyServerUnavailable(
                    f"{self.url} not ready after {timeout_s:.0f} s: {last_error}"
                )
            time.sleep(poll_s)


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# --- command line ---------------------------------------------------------------------------------


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    sub = parser.add_subparsers(dest="command", required=True)
    p_health = sub.add_parser("health", help="print /health; exit 0 only when ready")
    p_health.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    client = PolicyClient(args.url)
    try:
        health = client.health()
    except PolicyClientError as exc:
        print(f"[client] {exc}", file=sys.stderr)
        return 1
    if not args.quiet:
        print(json.dumps(health, indent=1))
    return 0 if health.get("ready") else 1


if __name__ == "__main__":
    sys.exit(main())

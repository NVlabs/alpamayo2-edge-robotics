# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve navigation waypoints on loopback with serialized BF16/FA2 inference.

The checkpoint is loaded, packed and sampled by ``alpamayo2_edge_robotics``; this module adds
the evaluation's request protocol, seeds and audit log.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import platform
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from vlnce_eval.policy import waypoints as wire

LOGGER = logging.getLogger("vlnce_eval.policy.server")

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
"""``.../evaluation/VLN-CE``; the git head of its checkout goes into ``/info``."""

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
WARMUP_INSTRUCTION = "walk forward and stop at the door."
JSON_CONTENT_TYPE = "application/json"


class RequestRejected(ValueError):
    """The request is well-formed on the wire but the policy cannot serve it as sent."""


# --- static facts for /info ---------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_digests(checkpoint_dir: Path) -> dict[str, str | None]:
    """sha256 of every file the model is loaded from; ``None`` where a file is absent."""
    from alpamayo2_edge_robotics.checkpoint import checkpoint_files

    started = time.perf_counter()
    digests: dict[str, str | None] = {}
    for name in checkpoint_files(Path(checkpoint_dir)):
        path = Path(checkpoint_dir) / name
        digests[name] = file_sha256(path) if path.is_file() else None
    LOGGER.info(
        "sha256 of %d checkpoint files in %.1f s", len(digests), time.perf_counter() - started
    )
    return digests


def file_stamps(paths: list[Path]) -> list[tuple[int, int, int] | None]:
    """Inode, size and modification time of each file; ``None`` where a file is absent."""
    stats = [path.stat() if path.is_file() else None for path in paths]
    return [stat and (stat.st_ino, stat.st_size, stat.st_mtime_ns) for stat in stats]


def tree_git_head(path: Path = PACKAGE_ROOT) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_static_info(port: int, checkpoint_dir: Path, seed_base: int) -> dict[str, Any]:
    """Everything ``/info`` reports that does not need the loaded model."""
    return {
        "protocol_version": wire.PROTOCOL_VERSION,
        "content_type": wire.CONTENT_TYPE,
        "contract": wire.contract_info(
            json.loads((checkpoint_dir / "config.json").read_text())["action_horizon"]
        ),
        "seed": wire.framing.seed_info(seed_base, request_override_allowed=False),
        "model": {"checkpoint": str(checkpoint_dir)},
        "server": {
            "host": DEFAULT_HOST,
            "port": int(port),
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "os_kernel": platform.release(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "tree_git_head": tree_git_head(),
            "package_root": str(PACKAGE_ROOT),
        },
    }


# --- the model behind the endpoints -------------------------------------------------------------


def check_checkpoint(config: Any) -> str:
    """Check that a checkpoint navigates under this protocol; return the embodiment to ask for.

    The evaluation executes waypoints that are spaced along the path: it asks for the
    checkpoint's embodiment whose ``action_interval_s`` is 0.

    Raises:
        ValueError: The checkpoint does not have exactly one such embodiment, or the number
            of its waypoints is other than the protocol's horizon allows.
    """
    wire.contract_info(config.action_horizon)
    spaced_along_path = [
        name
        for name, interval in zip(config.embodiment_names, config.action_interval_s)
        if interval == 0
    ]
    if len(spaced_along_path) != 1:
        raise ValueError(
            "the evaluation needs a checkpoint with exactly one embodiment whose waypoints "
            "are spaced along the path, not in time (action_interval_s 0 in config.json); "
            f"this one has {len(spaced_along_path) or 'none'}: embodiment_names "
            f"{list(config.embodiment_names)}, action_interval_s {list(config.action_interval_s)}"
        )
    if config.model_max_length != wire.MODEL_MAX_LENGTH:
        raise ValueError(f"the protocol packs prompts of up to {wire.MODEL_MAX_LENGTH} tokens")
    return spaced_along_path[0]


def model_source_identity() -> dict[str, Any]:
    """Hash the source files of the installed model package."""
    import alpamayo2_edge_robotics

    source = Path(alpamayo2_edge_robotics.__file__).resolve().parent
    digest = hashlib.sha256()
    modules = {}
    for path in sorted(source.rglob("*.py")):
        relative = str(path.relative_to(source))
        modules[relative] = file_sha256(path)
        digest.update(relative.encode() + b"\0")
        digest.update(modules[relative].encode() + b"\n")
    return {"path": str(source), "sha256": digest.hexdigest(), "modules": modules}


class PolicyService:
    """Load, warm up, pack and sample on one worker, and log each request."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        seed_base: int = 0,
        log_path: Path | None = None,
        device: str = "cuda",
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.seed_base = wire.framing.validate_seed_base(seed_base)
        self.warmup_s: float | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-infer")
        self._log_lock = threading.Lock()
        self._log_handle = open(log_path, "a", encoding="utf-8") if log_path else None
        try:
            self._executor.submit(self._load, device).result()
        except BaseException:
            self.close()
            raise

    def _load(self, device: str) -> None:
        import torch

        # Said here: the model package would point to its CPU mode, which the evaluation
        # does not have.
        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "The policy server needs a CUDA GPU and PyTorch finds none; the evaluation "
                "has no CPU mode"
            )
        import transformers

        from alpamayo2_edge_robotics.checkpoint import checkpoint_files, validate_checkpoint
        from alpamayo2_edge_robotics.policy import PromptTooLongError, WaypointPolicy

        files = [self.checkpoint_dir / name for name in checkpoint_files(self.checkpoint_dir)]
        stamps = file_stamps(files)
        self.digests = checkpoint_digests(self.checkpoint_dir)
        started = time.perf_counter()
        self._prompt_too_long = PromptTooLongError
        self.policy = WaypointPolicy(
            self.checkpoint_dir,
            device=device,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
        # The digests say what was loaded only if no file changed or was added in between.
        after = file_stamps(files)
        changed = [path.name for path, was, now in zip(files, stamps, after) if was != now]
        if changed:
            raise RuntimeError(
                f"{', '.join(changed)} of {self.checkpoint_dir} changed while the model loaded; "
                "start again when nothing writes to the directory"
            )
        validate_checkpoint(self.checkpoint_dir)
        config = self.policy.config
        self.embodiment = check_checkpoint(config)
        self.horizon = int(config.action_horizon)
        model = self.policy.model
        device_name = (
            torch.cuda.get_device_name(self.policy.device)
            if self.policy.device.type == "cuda"
            else self.policy.device.type
        )
        row = config.embodiment_id(self.embodiment)
        self.recipe = {
            "device": f"{self.policy.device} ({device_name})",
            "dtype": str(next(model.parameters()).dtype),
            "attn_implementation": str(config._attn_implementation),
            "attention_kernel": model.attention_kernel,
            "num_inference_steps": int(config.num_inference_steps),
            "embodiment": self.embodiment,
            "action_mean": config.action_mean[row],
            "action_std": config.action_std[row],
        }
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__}
        self.source = model_source_identity()
        self.load_s = time.perf_counter() - started
        LOGGER.info("model loaded in %.1f s: %s", self.load_s, self.recipe["attention_kernel"])

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def _run(self, request: wire.InferRequest, seed: int) -> tuple[np.ndarray, float, float, int]:
        started = time.perf_counter()
        batch = self.policy.pack(
            goal=request.instruction,
            frames=list(request.frames),
            frame_indices=request.frame_indices,
            embodiment=self.embodiment,
        )
        packed = time.perf_counter()
        actions = self.policy.sample(batch, seed=seed)
        sampled = time.perf_counter()
        chunk = wire.validate_chunk(actions[0].numpy(), horizon=self.horizon)
        length = int(batch["inputs"]["attention_mask"].sum())
        return chunk, packed - started, sampled - packed, length

    def infer(self, request: wire.InferRequest) -> wire.InferResponse:
        """Validate a request, derive its seed, sample and log the frame indices."""
        started = time.perf_counter()
        request = wire.validate_request(request)
        seed = wire.framing.derive_seed(request.episode_id, request.request_index, self.seed_base)
        try:
            chunk, pack_s, sample_s, sequence_length = self._executor.submit(
                self._run, request, seed
            ).result()
        except self._prompt_too_long as exc:
            raise RequestRejected(str(exc)) from exc
        response = wire.InferResponse(
            chunk=chunk,
            seed=seed,
            episode_id=request.episode_id,
            request_index=request.request_index,
            timings={
                "infer_s": time.perf_counter() - started,
                "pack_s": pack_s,
                "sample_s": sample_s,
            },
            sequence_length=sequence_length,
        )
        if self._log_handle is not None:
            line = {
                "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
                "episode_id": request.episode_id,
                "request_index": request.request_index,
                "frame_indices": request.frame_indices,
                "seed": seed,
                "timings": response.timings,
                "sequence_length": sequence_length,
                "chunk": chunk.tolist(),
            }
            with self._log_lock:
                self._log_handle.write(json.dumps(line, allow_nan=False) + "\n")
                self._log_handle.flush()
        return response

    def warm_up(self) -> float:
        """Initialize GPU libraries through the same worker and inference path as real calls."""
        request = wire.InferRequest(
            np.zeros((1, *wire.DEFAULT_FRAME_HW, 3), dtype=np.uint8),
            [0],
            WARMUP_INSTRUCTION,
            "warmup",
            0,
        )
        started = time.perf_counter()
        self.infer(request)
        self.warmup_s = time.perf_counter() - started
        return self.warmup_s

    def model_info(self) -> dict[str, Any]:
        return {
            "sha256": self.digests,
            **self.recipe,
            "model_max_length": self.policy.config.model_max_length,
            "model_source": self.source,
            "load_s": self.load_s,
            "warmup_s": self.warmup_s,
            **self.versions,
        }


# --- HTTP layer ---------------------------------------------------------------------------------


class PolicyHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server that becomes ready once a service is attached.

    ``service`` may be anything with ``infer(InferRequest) -> InferResponse`` and
    ``model_info() -> dict``; the handler never touches torch itself.
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], static_info: dict[str, Any]) -> None:
        super().__init__(address, PolicyRequestHandler)
        self.service: Any = None
        self.static_info = static_info
        self.started_monotonic = time.monotonic()
        self.requests_served = 0
        self.requests_failed = 0
        self.static_info.setdefault("server", {})["port"] = self.port

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Keep a client that closed its connection early out of the server's output.

        The launcher asks ``/health`` while the model loads and does not wait for the whole
        answer; that is no error of the server. Any other exception is reported as usual.
        """
        if isinstance(sys.exc_info()[1], ConnectionError):
            LOGGER.debug("%s closed its connection early", client_address)
            return
        super().handle_error(request, client_address)

    @property
    def ready(self) -> bool:
        return self.service is not None

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.ready else "loading",
            "ready": self.ready,
            "requests_served": self.requests_served,
            "requests_failed": self.requests_failed,
            "uptime_s": time.monotonic() - self.started_monotonic,
            "port": self.port,
            "pid": os.getpid(),
        }

    def info_payload(self) -> dict[str, Any]:
        info = json.loads(json.dumps(self.static_info))
        info["model"].update(self.service.model_info())
        info["server"].update(
            {
                "ready": self.ready,
                "requests_served": self.requests_served,
                "requests_failed": self.requests_failed,
                "uptime_s": time.monotonic() - self.started_monotonic,
            }
        )
        return info


class PolicyRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 120
    server: PolicyHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - base class signature
        LOGGER.debug("%s %s", self.address_string(), format % args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._send(status, json.dumps(payload, indent=1).encode("utf-8"), JSON_CONTENT_TYPE)

    def _send_error(self, status: int, message: str, kind: str) -> None:
        # The body of a refused request may be unread; closing keeps the stream in sync.
        self.close_connection = True
        self._send_json(status, {"error": message, "type": kind})

    def do_GET(self) -> None:  # noqa: N802 - http.server dispatch name
        path = urlsplit(self.path).path
        if path == "/health":
            payload = self.server.health_payload()
            self._send_json(200 if payload["ready"] else 503, payload)
        elif path == "/info":
            if not self.server.ready:
                self._send_error(503, "model is still loading", "NotReady")
            else:
                self._send_json(200, self.server.info_payload())
        else:
            self._send_error(
                404, f"unknown path {path}; endpoints: /health /info /infer", "NotFound"
            )

    def do_POST(self) -> None:  # noqa: N802 - http.server dispatch name
        path = urlsplit(self.path).path
        if path != "/infer":
            self._send_error(404, f"unknown path {path}; POST /infer", "NotFound")
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            length = -1
        if length < 0:
            self._send_error(411, "Content-Length required", "LengthRequired")
            return
        if length > wire.framing.MAX_BODY_BYTES:
            self._send_error(
                413, f"body of {length} bytes exceeds {wire.framing.MAX_BODY_BYTES}", "TooLarge"
            )
            return
        content_type = self.headers.get("Content-Type", "")
        if not content_type.startswith(wire.CONTENT_TYPE):
            self._send_error(
                415, f"Content-Type must be {wire.CONTENT_TYPE}", "UnsupportedMediaType"
            )
            return
        # Read the body before refusing, so a 503 never cuts a client off mid-upload.
        body = self.rfile.read(length)
        if len(body) != length:
            self._send_error(400, "body shorter than Content-Length", "BadRequest")
            return
        if not self.server.ready:
            self._send_error(503, "model is still loading", "NotReady")
            return
        try:
            request = wire.decode_request(body)
        except wire.framing.WireError as exc:
            self.server.requests_failed += 1
            self._send_error(400, str(exc), "WireError")
            return
        try:
            response = self.server.service.infer(request)
        except (wire.framing.WireError, RequestRejected) as exc:
            self.server.requests_failed += 1
            self._send_error(400, str(exc), type(exc).__name__)
            return
        except Exception as exc:
            self.server.requests_failed += 1
            LOGGER.exception(
                "infer failed for episode %s index %d", request.episode_id, request.request_index
            )
            self._send_error(500, f"{type(exc).__name__}: {exc}", "ServerError")
            return
        self.server.requests_served += 1
        self._send(200, wire.encode_response(response), wire.CONTENT_TYPE)


# --- entry point -------------------------------------------------------------------------------


def publish_bound_endpoint(server, path: Path, checkpoint: Path) -> None:
    """Atomically publish the already-bound loopback socket, including port-zero allocation."""
    host, port = server.server_address[:2]
    if host != DEFAULT_HOST or not 0 < int(port) < 65536:
        raise ValueError("expected a bound loopback endpoint")
    receipt = {
        "host": host,
        "port": int(port),
        "pid": os.getpid(),
        "checkpoint": str(checkpoint.resolve()),
        "bound": True,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("x") as stream:
        json.dump(receipt, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="0 picks a free port")
    parser.add_argument(
        "--gpu",
        default=None,
        help="CUDA_VISIBLE_DEVICES value, set before torch loads; omit to inherit the environment",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="checkpoint directory with config.json, processor, tokenizer and weights",
    )
    parser.add_argument(
        "--seed-base", type=int, default=0, help="added to every derived seed, in [0, 2**63)"
    )
    parser.add_argument(
        "--ready-file", type=Path, help="atomic receipt for the bound loopback port"
    )
    parser.add_argument(
        "--log-dir", default=None, help="append one JSON line per request to this directory"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="[policy-server %(asctime)s] %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        seed_base = wire.framing.validate_seed_base(args.seed_base)
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 2
    checkpoint_dir = Path(args.checkpoint).resolve()
    if not (checkpoint_dir / "config.json").is_file():
        LOGGER.error("no config.json under %s", checkpoint_dir)
        return 2

    static_info = build_static_info(args.port, checkpoint_dir, seed_base)
    server = PolicyHTTPServer((DEFAULT_HOST, args.port), static_info)
    http_thread = threading.Thread(target=server.serve_forever, name="policy-http", daemon=True)
    http_thread.start()
    url = f"http://{DEFAULT_HOST}:{server.port}"
    if args.ready_file is not None:
        publish_bound_endpoint(server, args.ready_file, checkpoint_dir)
    LOGGER.info(
        "listening on %s (loading); checkpoint %s seed_base %d", url, checkpoint_dir, seed_base
    )

    log_path = None
    if args.log_dir:
        log_dir = Path(args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"policy_requests_{server.port}.jsonl"
        LOGGER.info("request log %s", log_path)
    try:
        service = PolicyService(
            checkpoint_dir,
            seed_base=seed_base,
            log_path=log_path,
        )
        service.warm_up()
    except Exception:
        LOGGER.exception("model load failed; exiting")
        server.shutdown()
        server.server_close()
        return 1
    server.service = service
    if args.log_dir:
        (Path(args.log_dir) / "info.json").write_text(
            json.dumps(server.info_payload(), indent=2) + "\n"
        )
    LOGGER.info("ready at %s", url)

    stop = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        LOGGER.info("signal %d received; shutting down", signum)
        stop.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    while not stop.is_set():
        stop.wait(1.0)
    server.shutdown()
    server.server_close()
    service.close()
    LOGGER.info(
        "stopped after %d requests (%d failed)", server.requests_served, server.requests_failed
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

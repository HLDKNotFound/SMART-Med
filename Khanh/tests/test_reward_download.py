"""Exercise Molab's download recovery without loading Torch or any model."""

import ast
import json
import math
import re
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def helpers():
    notebook = Path(__file__).resolve().parents[1] / "notebooks/reward/finetune_molab.py"
    setup = next(node for node in ast.parse(notebook.read_text()).body if isinstance(node, ast.FunctionDef))
    names = {"hub_retry_delay", "hub_call", "download_judge_dataset"}
    functions = [node for node in setup.body if isinstance(node, ast.FunctionDef) and node.name in names]
    clock = SimpleNamespace(now=0.0, waits=[])

    def sleep(seconds):
        clock.waits.append(seconds)
        clock.now += seconds

    ui = SimpleNamespace(md=lambda message: message, output=SimpleNamespace(replace=lambda message: None))
    namespace = {
        "Path": Path, "json": json, "math": math, "re": re, "mo": ui,
        "parsedate_to_datetime": parsedate_to_datetime,
        "time": SimpleNamespace(monotonic=lambda: clock.now, time=lambda: 0, sleep=sleep),
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(notebook), "exec"), namespace)
    return namespace, clock


def http_error(status, headers=None):
    error = RuntimeError(f"HTTP {status}")
    error.response = SimpleNamespace(status_code=status, headers=headers or {})
    return error


@pytest.mark.parametrize("headers,expected", [
    ({"Retry-After": "12"}, 13),
    ({"retry-after": "Thu, 01 Jan 1970 00:00:20 GMT"}, 21),
    ({"RateLimit": '"api";r=0;t=42'}, 43),
    ({"Retry-After": "invalid"}, 310),
    ({}, 310),
])
def test_rate_limit_wait_uses_server_reset_or_full_window(helpers, headers, expected):
    namespace, _ = helpers
    assert namespace["hub_retry_delay"](http_error(429, headers), 0) == expected


def test_wrapped_rate_limit_and_nonretryable_errors(helpers):
    namespace, _ = helpers
    wrapped = RuntimeError("HF metadata download failed")
    wrapped.__cause__ = http_error(429)
    assert namespace["hub_retry_delay"](wrapped, 0) == 310
    for code in (400, 401, 403, 404):
        assert namespace["hub_retry_delay"](http_error(code), 0) is None
    assert namespace["hub_retry_delay"](http_error(503), 1) == 10


def test_retry_resumes_after_quota_wait(helpers):
    namespace, clock = helpers
    attempts = []

    def download(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise http_error(429)
        return "cached-or-downloaded-file"

    assert namespace["hub_call"](download, label="image", revision="fixed-sha") == "cached-or-downloaded-file"
    assert attempts == [{"revision": "fixed-sha"}] * 2
    assert sum(clock.waits) == 310
    assert max(clock.waits) <= 10


def test_retries_are_bounded_and_auth_errors_fail_immediately(helpers):
    namespace, clock = helpers
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise http_error(429, {"Retry-After": "0"})

    with pytest.raises(RuntimeError, match="429"):
        namespace["hub_call"](fail, label="image", attempts=3)
    assert len(calls) == 3
    assert sum(clock.waits) == 2
    clock.waits.clear()
    with pytest.raises(RuntimeError, match="401"):
        namespace["hub_call"](lambda: (_ for _ in ()).throw(http_error(401)), label="image")
    assert clock.waits == []


def test_reuses_partial_snapshot_and_downloads_only_referenced_images(helpers, tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub._local_folder import write_download_metadata

    namespace, _ = helpers
    revision = "a" * 40
    # Simulate files completed by snapshot_download before its 429 failure.
    (tmp_path / "imgs").mkdir()
    records = [
        {"images": ["./imgs/a.png", "imgs/b.png"]},
        {"images": ["imgs/a.png"]},
    ]
    (tmp_path / "judge.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    for filename in ("imgs/a.png", "imgs/b.png"):
        (tmp_path / filename).write_bytes(b"already-downloaded")
    for filename in ("judge.jsonl", "imgs/a.png", "imgs/b.png"):
        write_download_metadata(tmp_path, filename, revision, "etag")
    from huggingface_hub import file_download

    def no_network(**kwargs):
        pytest.fail("A completed file at the pinned commit must not issue a metadata request")

    monkeypatch.setattr(file_download, "_get_metadata_or_catch_error", no_network)
    calls = []

    def download(**kwargs):
        calls.append(kwargs["filename"])
        return hub.hf_hub_download(**kwargs)

    namespace["hf_hub_download"] = download
    assert namespace["download_judge_dataset"](tmp_path, "owner/dataset", revision, None) == 2
    assert calls == ["judge.jsonl", "imgs/a.png", "imgs/b.png"]


def test_dataset_rejects_escaping_image_before_download(helpers, tmp_path):
    namespace, _ = helpers
    source = tmp_path / "judge.jsonl"
    source.write_text(json.dumps({"images": ["../escape.png"]}) + "\n")
    calls = []

    def download(**kwargs):
        calls.append(kwargs["filename"])
        return str(source)

    namespace["hf_hub_download"] = download
    with pytest.raises(ValueError, match="escapes"):
        namespace["download_judge_dataset"](tmp_path, "owner/dataset", "a" * 40, None)
    assert calls == ["judge.jsonl"]

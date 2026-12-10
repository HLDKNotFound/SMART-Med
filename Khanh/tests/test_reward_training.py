"""Test the Molab process launcher and failure reporting without a GPU."""

import ast
import os
import re
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def helpers():
    notebook = Path(__file__).resolve().parents[1] / "notebooks/reward/finetune_molab.py"
    setup = next(node for node in ast.parse(notebook.read_text()).body if isinstance(node, ast.FunctionDef))
    names = {"build_train_command", "build_training_env", "training_log_excerpt", "run_training"}
    functions = [node for node in setup.body if isinstance(node, ast.FunctionDef) and node.name in names]
    config = next(node for node in setup.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "REWARD_CONFIG" for target in node.targets))
    namespace = {
        "sys": sys, "re": re, "subprocess": subprocess, "time": time, "deque": deque,
        "mo": SimpleNamespace(md=lambda text: text, output=SimpleNamespace(replace=lambda text: None)),
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(notebook), "exec"), namespace)
    return namespace, ast.literal_eval(config.value)


def test_command_uses_notebook_python_without_launcher(helpers, tmp_path):
    namespace, config = helpers
    settings = {"epochs": 10, "torch_dtype": "bfloat16", "batch_size": 2, "gradient_accumulation": 24}
    command = namespace["build_train_command"](tmp_path, tmp_path, tmp_path, config, settings)
    assert command[:3] == [sys.executable, "-m", "swift.cli.sft"]
    options = dict(zip(command[3::2], command[4::2]))
    assert options["--num_train_epochs"] == "10"
    assert options["--gradient_accumulation_steps"] == "24"
    assert options["--loss_scale"] == "default"


def test_child_env_is_single_process_and_keeps_gpu_selection(helpers):
    namespace, _ = helpers
    original = {
        "NPROC_PER_NODE": "1", "NNODES": "2", "WORLD_SIZE": "8",
        "RANK": "1", "LOCAL_RANK": "1", "MASTER_PORT": "1234",
        "TORCHELASTIC_RUN_ID": "old-job", "CUDA_VISIBLE_DEVICES": "GPU-abc,GPU-def",
        "PATH": "/env/bin", "HF_HOME": "/cache/huggingface",
    }
    result = namespace["build_training_env"](original, token="test-token")
    assert not set(result) & {"NPROC_PER_NODE", "NNODES", "WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_PORT", "TORCHELASTIC_RUN_ID"}
    assert result["CUDA_VISIBLE_DEVICES"] == "GPU-abc"
    assert result["HF_HOME"] == "/cache/huggingface"
    assert result["HF_TOKEN"] == "test-token"
    assert result["PYTHONUNBUFFERED"] == "1"
    assert original["WORLD_SIZE"] == "8"


def test_child_forces_pytorch_despite_inherited_tensorflow_settings(helpers, tmp_path):
    namespace, _ = helpers
    inherited = {
        **os.environ, "USE_TORCH": "0", "USE_TF": "1",
        "USE_FLAX": "1", "FORCE_TF_AVAILABLE": "1",
    }
    child_env = namespace["build_training_env"](inherited)
    # These values must be in place at process startup, before any library
    # import; changing os.environ in an already-imported parent is insufficient.
    script = (
        "import os; "
        "assert os.environ['USE_TORCH'] == '1'; "
        "assert os.environ['USE_TF'] == '0'; "
        "assert os.environ['USE_FLAX'] == '0'; "
        "assert os.environ['FORCE_TF_AVAILABLE'] == '0'; "
        "print('PyTorch-only child environment OK')"
    )
    log = tmp_path / "preflight.log"
    namespace["run_training"]([sys.executable, "-c", script], tmp_path, child_env, log)
    assert "PyTorch-only child environment OK" in log.read_text()
    assert inherited["USE_TF"] == inherited["FORCE_TF_AVAILABLE"] == "1"


def test_setup_sets_backend_switches_before_library_imports(monkeypatch):
    notebook = Path(__file__).resolve().parents[1] / "notebooks/reward/finetune_molab.py"
    setup = next(node for node in ast.parse(notebook.read_text()).body if isinstance(node, ast.FunctionDef))
    for key in ("USE_TORCH", "USE_TF", "USE_FLAX", "FORCE_TF_AVAILABLE"):
        monkeypatch.setenv(key, "AUTO")
    prefix = []
    for node in setup.body:
        if isinstance(node, ast.Import) and node.names[0].name != "os":
            break
        prefix.append(node)
    # Only execute the setup prefix, before the first subsequent import.
    # No Torch/Transformers installation is needed for this ordering check.
    with monkeypatch.context() as context:
        for key in ("USE_TRITON_FP8", "HF_HUB_DISABLE_XET", "PYTORCH_CUDA_ALLOC_CONF", "IMAGE_MAX_TOKEN_NUM", "VIDEO_MAX_TOKEN_NUM", "FPS_MAX_FRAMES"):
            context.setenv(key, os.environ.get(key, ""))
        exec(compile(ast.Module(body=prefix, type_ignores=[]), str(notebook), "exec"), {})
        assert os.environ["USE_TORCH"] == "1"
        assert os.environ["USE_TF"] == os.environ["USE_FLAX"] == os.environ["FORCE_TF_AVAILABLE"] == "0"


def test_failure_preserves_root_traceback_before_long_launcher_summary(helpers, tmp_path):
    namespace, _ = helpers
    log = tmp_path / "training.log"
    # Reproduce a root exception pushed out of the original 40-line log tail.
    script = (
        'print("Traceback (most recent call last):")\n'
        'print("ValueError: original root failure test-token")\n'
        'for i in range(250): print("launcher summary", i)\n'
        'print("ChildFailedError: worker exited")\n'
        'raise SystemExit(1)\n'
    )
    with pytest.raises(RuntimeError) as raised:
        namespace["run_training"]([sys.executable, "-c", script], tmp_path, os.environ.copy(), log, token="test-token")
    message = str(raised.value)
    assert "ValueError: original root failure [REDACTED]" in message
    assert "ChildFailedError" in message
    assert "test-token" not in message
    assert "test-token" not in log.read_text()
    assert "ValueError: original root failure" in (tmp_path / "failure_excerpt.txt").read_text()


def test_successful_child_does_not_create_failure_excerpt(helpers, tmp_path):
    namespace, _ = helpers
    log = tmp_path / "training.log"
    namespace["run_training"]([sys.executable, "-c", 'print("completed")'], tmp_path, os.environ.copy(), log)
    assert log.read_text().strip() == "completed"
    assert not (tmp_path / "failure_excerpt.txt").exists()

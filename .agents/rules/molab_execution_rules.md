# 🚀 Molab Execution & Troubleshooting Rules

Mandatory technical standards to ensure all notebooks (`.ipynb` and `.py`) execute cleanly without DAG conflicts on the **molab** (marimo cloud) platform.

---

## 1. Core Principle: Variable & Import Management on Molab (Marimo DAG)

### 1.1. Global Variable Uniqueness Rule
- In marimo and molab, **each variable or imported module may be defined/imported in ONLY ONE cell**.
- **Common Pitfall:** Cell 1 imports `random, shutil, zipfile, sys, Path`, and a later cell repeats `import random`, `import shutil`, `import zipfile`, or `from pathlib import Path`.
- **Severe Consequence:** Marimo detects the conflict (`This cell redefines variables from other cells`) and **automatically disables the entire first cell (`Cell not run`)**, causing cascading `NameError` failures across downstream cells.

### 1.2. Correct Patterns
1. **For `.ipynb` files (run on Molab):**
   - Place all `import` statements only in the first cell (Setup/Environment cell).
   - Never repeat `import X` in any subsequent cell.
   - If a temporary import is needed inside a cell, import it inside a function body (`def my_func(): import X`).
2. **For `.py` files (native Marimo):**
   - Variables/modules exported from a cell must be listed in its `return (var1, var2, ...)` tuple.
   - Dependent cells receive them as parameters: `@app.cell def _(var1, var2):`.
   - For cell-local temporary variables not shared outside, prefix with an underscore: `_temp_var = ...`.

### 1.3. Pre-Flight Conflict Checks
- **For `.py` files (native Marimo)**:
  - Declare all dependencies in the PEP 723 metadata header (`# /// script ... # ///`) at the top of the file so Molab can provision the environment automatically.
  - Run the DAG & syntax linter before uploading to Molab:
    ```bash
    marimo check path/to/notebook_molab.py
    ```
- **For `.ipynb` files (run on Molab)**:
```python
import json, ast

def check_notebook_ast(ipynb_path: str):
    with open(ipynb_path, "r") as f:
        nb = json.load(f)
    defs = {}
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            tree = ast.parse("".join(c["source"]))
            for node in tree.body:
                names = []
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [a.asname or a.name.split('.')[0] for a in node.names]
                elif isinstance(node, ast.Assign):
                    names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                for n in names:
                    if not n.startswith("_"):
                        assert n not in defs, f"CONFLICT on {n}: Cell {defs[n]} vs Cell {idx}"
                        defs[n] = idx
    print("✅ ZERO CONFLICTS")
```

---

## 2. Dynamic Paths & Cloud Environment Auto-Detection

Molab runs on cloud containers with varying directory layouts (`/marimo`, `/workspace`, `/content`, or `Path.cwd()`). Always resolve paths dynamically instead of hardcoding:

```python
from pathlib import Path

possible_roots = [
    Path.cwd(),
    Path("/marimo"),
    Path("/workspace"),
    Path("/content"),
    Path.cwd().parent,
]
WORKSPACE_ROOT = next(
    (r.resolve() for r in possible_roots if (r / "SMART-Med").exists() or (r / "src").exists()),
    Path.cwd().resolve(),
)
```

---

## 3. GPU Memory Management & Execution Modes

- Enable CUDA optimizations when a GPU is available:
  ```python
  import torch
  if torch.cuda.is_available():
      torch.backends.cuda.matmul.allow_tf32 = True
      torch.backends.cudnn.allow_tf32 = True
      torch.backends.cudnn.benchmark = True
  ```
- Save checkpoint outputs (CSV/JSONL) after each batch or dataset to prevent data loss if the cloud session disconnects.

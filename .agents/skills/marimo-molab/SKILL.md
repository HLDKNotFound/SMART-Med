---
name: marimo-molab
description: Comprehensive rules, patterns, standards, and procedures for creating reactive Python notebooks with marimo (https://docs.marimo.io/) and deploying or running them on molab (molab.marimo.io). Use whenever working with marimo notebooks (.py), reactive execution DAGs, molab badges/cloud, or converting notebooks.
---

# Marimo & Molab Comprehensive Skill

Comprehensive guide, standards, and required rules for building notebooks with **marimo** (reactive Python notebooks) and the **molab** cloud platform ([molab.marimo.io](https://molab.marimo.io/)).

---

## 1. Core Concepts: What are Marimo & Molab?

- **marimo** is a next-generation Python notebook framework stored as **pure Python files (`.py`)** rather than JSON like Jupyter (`.ipynb`). marimo runs on a **Reactive Dataflow Programming** model (DAG — Directed Acyclic Graph).
- **molab** ([molab.marimo.io](https://molab.marimo.io/) or [molab.new](https://molab.new)) is marimo's official cloud workspace (similar to Google Colab for Jupyter). molab provides free cloud GPU/CPU runtimes, GitHub sync, client-side WebAssembly (WASM) execution, and pre-rendered session snapshots.

---

## 2. Core Rules for Marimo & Molab

When creating or editing notebooks for marimo and molab, you **MUST** follow these rules:

### Rule 1: Pure Python File Structure & PEP 723
Every `.py` notebook must include:
1. A **PEP 723 metadata block** declaring dependencies and Python version (so molab and `uvx` can provision an isolated sandbox automatically).
2. App initialization: `app = marimo.App(...)`.
3. Cells decorated with `@app.cell`, accepting input parameters (references) and returning a tuple of created variables (definitions).
4. Standard entrypoint: `if __name__ == "__main__": app.run()`.

```python
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "polars",
# ]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")

@app.cell
def _():
    import marimo as mo
    import numpy as np
    return mo, np

@app.cell
def _(mo):
    slider = mo.ui.slider(1, 100, value=20, label="Count")
    slider
    return (slider,)

if __name__ == "__main__":
    app.run()
```

### Rule 2: Global Variable Uniqueness
- **Every global variable may be defined in ONLY ONE cell.** Never redefine the same variable name in another cell.
- For cell-local temporary variables not shared outside the cell, **prefix with an underscore `_`** (e.g., `_temp = ...`).
- *Note*: Only use the `_` prefix for 1–2 genuine temporary variables; avoid prefixing every variable in a cell.

### Rule 3: No Cross-Cell Mutation
- marimo infers dependencies via static AST read/write analysis. **marimo does NOT track in-place mutations** such as `.append()`, `.extend()`, `dict[key] = val`, or `df['col'] = ...` performed in a different cell from where the object was created.
- **Rule**: Always create a new object rather than mutating an object from an earlier cell:
  - ❌ *Wrong:* Cell 1: `items = [1, 2]`; Cell 2: `items.append(3)` (downstream cells will not re-run).
  - ✅ *Correct:* Cell 2: `new_items = items + [3]`.
- Mutating an object within the same cell that defines it is completely valid.

### Rule 4: Cell Rendering — Only the Final Expression is Displayed
- marimo **only renders the final expression** of a cell in the UI.
- Indented expressions inside `if` blocks or `for` loops **will not render**.
  - ❌ *Wrong:*
    ```python
    @app.cell
    def _(condition, mo):
        if condition:
            mo.md("Content")  # Not displayed!
        return
    ```
  - ✅ *Correct:*
    ```python
    @app.cell
    def _(condition, mo):
        msg = mo.md("Content") if condition else mo.md("Other content")
        msg  # Final expression is rendered
        return
    ```

### Rule 5: No Redundant `if` Guards Blocking Execution
- Do not wrap an entire cell in `if var is not None:`—marimo's DAG already defers cell execution until input variables are ready.
- To conditionally halt a cell when data is not yet loaded or waiting for a button click, use:
  `mo.stop(condition, [waiting_output])`

### Rule 6: State Management (Reactivity vs `mo.state()`)
- In 99% of cases, **DAG reactivity is your state management**. When a user interacts with `slider`, simply read `slider.value` in a downstream cell.
- Only use `mo.state()` when:
  1. Accumulating state from callbacks (e.g., appending items to a todo list on button click).
  2. Implementing bidirectional sync between UI elements.
- **Forbidden**: Never store `mo.ui.*` components inside `mo.state()`.

### Rule 7: Script Mode vs Interactive Mode
- Support both interactive UI and headless/batch script execution:
  Check with: `is_script = mo.app_meta().mode == "script"`
- Rule: **Always instantiate and display all UI widgets**. Only swap the data source in script mode (e.g., use default/mock inputs automatically instead of waiting for user clicks).

### Rule 8: Performance Optimization for Expensive Notebooks
- **`@mo.cache`**: In-memory cache for the current session.
- **`@mo.persistent_cache`**: Disk-backed cache persisting across notebook restarts.
- **`mo.lazy(...)`**: Defer rendering large tables or heavy computations until visible in the viewport or tab.
- **Freeing RAM**: Wrap large intermediate computations in a local helper function so Python's garbage collector reclaims large objects immediately when the function returns.

---

## 3. Molab Cloud Platform & Badge Standards

The **molab** platform has specific conventions:

### 3.1. Molab URL Format
Standard URL format to open any GitHub-hosted marimo notebook on molab:
```
https://molab.marimo.io/github/{owner}/{repo}/blob/{branch}/{path_to_notebook}
```
- `{owner}/{repo}`: GitHub organization/user and repository name.
- `{branch}`: Default branch (usually `main`).
- `{path_to_notebook}`: Path to the `.py` notebook from the repo root.

### 3.2. `/wasm` Suffix Rule
- **Default**: When creating a new molab badge, do **NOT** append `/wasm` unless explicitly requested.
- **Required Exception**: When migrating legacy links from `marimo.app/...`, you **MUST** append `/wasm` to the URL (since `marimo.app` runs client-side WASM).
  Example: `https://molab.marimo.io/github/owner/repo/blob/main/demo.py/wasm`

### 3.3. Standard Molab Badge Format
- Markdown:
  ```markdown
  [![Open in molab](https://marimo.io/molab-shield.svg)](URL_MOLAB)
  ```
- HTML:
  ```html
  <a href="URL_MOLAB"><img src="https://marimo.io/molab-shield.svg" alt="Open in molab" /></a>
  ```

### 3.4. Exporting Session Snapshots for Molab Previews
To give users an instant, pre-rendered preview on molab without re-running from scratch:
```bash
uvx marimo export session notebook.py
# Or for an entire directory with sandboxed execution:
uvx marimo export session folder/ --sandbox --continue-on-error --force-overwrite
```

### 3.5. WebAssembly (WASM) Compatibility Checks for Molab
If the notebook is intended to run in WASM mode (client-side in the browser without a backend):
1. Run the WASM linter:
   ```bash
   marimo check <notebook.py> --select MW --format json
   ```
   - `MW001`: Detects modules unsupported on Pyodide (`subprocess`, `tkinter`, threading primitives, etc.).
   - `MW002`: Detects unsafe system calls (`os.system`, `os.fork`, etc.).
   - `MW003`: Checks whether packages have WASM-compatible wheels on PyPI.
2. Memory limit: Browser WASM has a hard 2GB RAM ceiling.
3. Escape hatch: For non-WASM libraries (such as heavy PyTorch), use the `sys_platform != 'emscripten'` marker combined with `cache_cells = true` and precomputed exports:
   ```bash
   marimo export html-wasm notebook.py -o out/ --execute
   ```

---

## 4. Essential Marimo CLI Commands

| Task | CLI Command |
| :--- | :--- |
| **Create or edit interactively** | `uvx marimo edit notebook.py` |
| **Edit in an isolated sandbox** | `uvx marimo edit --sandbox notebook.py` |
| **Run as a web app** | `uvx marimo run --sandbox notebook.py` |
| **Syntax & DAG linter check** | `uvx marimo check notebook.py` |
| **Run tests (pytest on `test_` cells)** | `pytest notebook.py` |
| **Export to HTML** | `uvx marimo export html notebook.py -o index.html` |
| **Export standalone HTML-WASM** | `uvx marimo export html-wasm notebook.py -o out_dir/` |
| **Export session snapshot for molab** | `uvx marimo export session notebook.py` |
| **Convert Jupyter to marimo** | `uvx marimo convert notebook.ipynb -o notebook.py` |

---

## 5. Detailed Reference Guides

For deep dives on specific topics, consult the attached reference files:
- [Reactivity & DAG Rules](./references/REACTIVITY.md): Graph execution model, variable scoping, mutation rules.
- [Molab Cloud & Badges](./references/MOLAB.md): Molab deployment, session snapshots, badge standards.
- [UI & State Management](./references/UI_AND_STATE.md): `mo.ui` widgets, forms, layouts, and `mo.state`.
- [Optimization & SQL](./references/OPTIMIZATION_AND_SQL.md): `mo.stop`, `mo.cache`, `mo.lazy`, DuckDB SQL (`mo.sql`).
- [WASM Compatibility](./references/WASM_COMPATIBILITY.md): Pyodide constraints and lint rules MW001–MW003.

# Reactivity & DAG Execution Rules in marimo

## 1. Directed Acyclic Graph (DAG) Model

Every marimo notebook is a collection of cells. marimo performs static AST analysis on each cell to build a DAG:
- **References (Inputs)**: All global variables read by a cell (passed as parameters to `def _(...)`).
- **Definitions (Outputs)**: All global variables created by a cell (listed in `return (...)`).

### Execution Order
- Execution order is determined solely by the **DAG** topological order, **independent of top-to-bottom cell position** on the page.
- Whenever a cell runs, all downstream cells depending on its output variables automatically re-run.

---

## 2. Variable Uniqueness Rule

Across the entire notebook, each global variable name may be assigned/defined in **only one cell**.
Defining the same variable name in two different cells raises `MultipleDefinitionsError` and halts those cells to prevent ambiguous DAG state.

### Cell-Local Variables
If you need intermediate temporary variables that should not be exposed to other cells:
- Prefix the variable name with an underscore `_` (e.g., `_tmp`, `_calc_res`).
- Variables prefixed with `_` are cell-local and do not need to be included in `return`.
- Do not overuse `_` for every variable in a cell; reserve it for 1–2 genuine temporaries.

```python
@app.cell
def _(data):
    _intermediate = process_step_one(data)
    final_result = process_step_two(_intermediate)
    return (final_result,)
```

---

## 3. No Cross-Cell Mutation

marimo cannot hook into Python's runtime memory to track in-place mutations.
- ❌ **Don't**:
  ```python
  # Cell A
  my_list = [1, 2, 3]
  return (my_list,)

  # Cell B
  my_list.append(4)  # The DAG does NOT detect this change!
  ```
- ✅ **Do**:
  ```python
  # Cell B
  updated_list = my_list + [4]
  return (updated_list,)
  ```
- Note: Mutating a variable inside the same cell that creates it is completely valid.

---

## 4. Deleting Cells & Scrubbing Hidden State

- When you delete a cell in marimo, marimo automatically scrubs all variables created by that cell from memory.
- Any cell referencing those deleted variables is disabled or flagged with a missing-variable error, ensuring **hidden state never exists** as in Jupyter notebooks.

---

## 5. Top-Level Functions & Classes

To make a function or class reusable and importable from another Python file (`from my_notebook import my_func`):
1. Define a setup cell using the `with app.setup:` context manager (only one setup cell per notebook).
2. Use the `@app.function` decorator for a cell containing a single function.

```python
with app.setup:
    import numpy as np

@app.function
def compute_mean(arr):
    return np.mean(arr)
```

# UI Components & State Management in marimo

## 1. Core UI Components (`mo.ui.*`)

marimo provides a rich library of automatically reactive widgets:

- **Data & Tables**:
  - `mo.ui.table(data, selection='single'|'multi', sortable=True, filterable=True)`: Interactive data table.
  - `mo.ui.dataframe(df)`: DataFrame viewer with search, filtering, and pagination.
  - `mo.ui.data_explorer(df)`: Visual DataFrame explorer.
- **Charts**:
  - `mo.ui.altair_chart(chart)`: Altair chart reactive to selection brushes.
  - `mo.ui.plotly(fig)`: Interactive Plotly chart.
- **Inputs & Controls**:
  - `mo.ui.slider(start, stop, step=1, value=..., label=...)`
  - `mo.ui.range_slider(start, stop, value=(start, stop), label=...)`
  - `mo.ui.number(start=..., stop=..., value=..., label=...)`
  - `mo.ui.text(value='', placeholder='', label=...)`
  - `mo.ui.text_area(value='', placeholder='', label=...)`
  - `mo.ui.checkbox(value=False, label=...)`
  - `mo.ui.radio(options=[...], value=..., label=...)`
  - `mo.ui.dropdown(options=[...], value=..., label=...)`
  - `mo.ui.multiselect(options=[...], value=[...], label=...)`
  - `mo.ui.date(value=None, label=...)`
  - `mo.ui.button(label='Click me', value=None)`
  - `mo.ui.run_button(label='Run cell')`
  - `mo.ui.file(filetypes=[...], multiple=False)`
  - `mo.ui.chat()`: Conversational chatbot UI.

---

## 2. Batching Forms with `.batch().form()`

To prevent the notebook from re-running on every keystroke or widget change, group widgets into a single form:

```python
form = (
    mo.md(
        """
        ### Parameter Settings
        - Model: {model}
        - Temperature: {temp}
        - System Prompt: {prompt}
        """
    )
    .batch(
        model=mo.ui.dropdown(options=["gpt-4o", "claude-3-5-sonnet", "gemini-1.5-pro"]),
        temp=mo.ui.slider(0.0, 1.0, step=0.1, value=0.7),
        prompt=mo.ui.text(value="You are a helpful assistant."),
    )
    .form(
        submit_button_label="Initialize",
        show_clear_button=True,
        clear_on_submit=False
    )
)
form
```
In the next cell, simply read `form.value['model']`, `form.value['temp']`, etc. Downstream cells only run when the user clicks **Initialize**.

---

## 3. Layouts

- `mo.hstack([elem1, elem2], justify='start'|'center'|'space-between')`: Horizontal stack.
- `mo.vstack([elem1, elem2])`: Vertical stack.
- `mo.sidebar(content)`: Left sidebar panel.
- `mo.tabs({"Tab 1": content1, "Tab 2": content2})`: Tabbed layout.
- `mo.accordion({"Section 1": content1})`: Collapsible accordion sections.
- `mo.callout(content, kind='info'|'warn'|'danger'|'success')`: Highlighted callout box.

---

## 4. State Management: Reactivity vs `mo.state()`

### Principle 1: Prefer Natural Reactivity
Whenever you assign a variable or interact with a widget (`slider.value`), all cells receiving that variable as a parameter automatically re-run. **No manual state management code is needed.**

### Principle 2: When to Use `mo.state()`
Only use `mo.state()` when you need **accumulated state from independent events** or **bidirectional synchronization**.

Syntax:
```python
get_state, set_state = mo.state(initial_value)
```

Accumulating Todo List Example:
```python
# Cell 1: Initialize state
@app.cell
def _(mo):
    get_todos, set_todos = mo.state([])
    return get_todos, set_todos

# Cell 2: Add-task form
@app.cell
def _(mo, set_todos):
    task_input = mo.ui.text(label="New Task")
    add_btn = mo.ui.button(
        label="Add",
        on_click=lambda _: set_todos(lambda prev: prev + [task_input.value])
    )
    mo.hstack([task_input, add_btn])
    return

# Cell 3: Display (automatically re-runs when get_todos changes)
@app.cell
def _(mo, get_todos):
    mo.md("\n".join(f"- {task}" for task in get_todos()))
    return
```

### State Anti-Patterns:
1. ❌ **Never store `mo.ui.*` components inside `mo.state()`** (causes infinite loops or breaks reactivity).
2. ❌ Do not use `on_change` to assign variables if you only want to read a widget's value in another cell (read `.value` directly).
3. ✅ Keep cells **idempotent**: cells receiving identical inputs should always produce identical outputs.

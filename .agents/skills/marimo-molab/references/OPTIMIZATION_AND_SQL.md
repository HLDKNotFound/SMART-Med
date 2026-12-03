# Optimization, Expensive Notebooks & SQL in marimo

## 1. Flow Control with `mo.stop()`

When a cell performs heavy computation or depends on a prerequisite (e.g., a file upload or a manual button click):
```python
@app.cell
def _(mo, uploaded_file):
    mo.stop(uploaded_file.value is None, mo.md("⚠️ *Please upload a data file to continue...*"))
    
    # Code below ONLY runs when the condition above is False (i.e., file is uploaded)
    data = process_file(uploaded_file.value)
    return (data,)
```

### Combining with a Manual Run Button (`mo.ui.run_button`):
```python
@app.cell
def _(mo):
    run_btn = mo.ui.run_button(label="Start Model Training", kind="warn")
    run_btn
    return (run_btn,)

@app.cell
def _(mo, run_btn, dataset):
    mo.stop(not run_btn.value, mo.md("Click the button above to start training."))
    model = train_model(dataset)
    return (model,)
```

---

## 2. Caching in marimo

### `@mo.cache` (In-Memory Session Cache)
Caches function return values in RAM for the current session. Calling the function with identical arguments returns immediately:
```python
@mo.cache
def expensive_query(query_str: str):
    return run_query(query_str)
```

### `@mo.persistent_cache` (Disk-Based Cache)
Persists cached results to disk across notebook or server restarts:
```python
@mo.persistent_cache
def compute_embeddings(documents: list[str]):
    return embedding_model.encode(documents)
```

---

## 3. Deferred Loading with `mo.lazy()`

`mo.lazy()` defers rendering or computation until the element enters the user's viewport or its containing tab is selected:

```python
# Only render the table when the user scrolls to it:
mo.lazy(mo.ui.table(huge_dataframe))

# Only compute when the user switches to the "Details" tab:
mo.ui.tabs({
    "Overview": overview_chart,
    "Details": mo.lazy(lambda: compute_detailed_metrics(df)),
})
```

---

## 4. RAM Memory Management

Because global variables in marimo are retained in RAM for the DAG:
- If a step produces huge intermediate objects (e.g., multi-gigabyte raw arrays), wrap it inside an inner helper function so Python's garbage collector reclaims the memory immediately upon return:

```python
@app.cell
def _():
    def _compute():
        raw_big_data = load_10gb_file()
        summary = aggregate(raw_big_data)
        return summary  # raw_big_data is freed immediately here
    
    final_summary = _compute()
    return (final_summary,)
```

---

## 5. Direct SQL Queries (`mo.sql`)

marimo ships with a built-in DuckDB in-memory engine, allowing SQL queries directly against in-scope DataFrames (Pandas or Polars):

```python
@app.cell
def _(df, mo):
    filtered_df = mo.sql(
        f"""
        SELECT 
            region, 
            COUNT(*) AS total_sales,
            AVG(revenue) AS avg_revenue
        FROM df
        WHERE status = 'completed'
        GROUP BY region
        ORDER BY total_sales DESC
        """,
        output=True
    )
    return (filtered_df,)
```

### Other Database Engines:
Pass a connection via the `engine` parameter:
- **DuckDB file database**: `duckdb.connect("analytics.db", read_only=True)`
- **SQLAlchemy / SQLModel**: `sqlalchemy.create_engine("postgresql://...")`
- **PyIceberg Catalog**: `RestCatalog(...)`

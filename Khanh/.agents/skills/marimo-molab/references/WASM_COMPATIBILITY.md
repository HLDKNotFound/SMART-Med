# WebAssembly (WASM) & Pyodide Compatibility Rules

When running a notebook in the browser (molab WASM mode via `/wasm` URLs, marimo playground, or standalone HTML exported via `marimo export html-wasm`), the runtime is **Pyodide** compiled to WebAssembly.

---

## 1. Automated WASM Lint Rules (`marimo check`)

Run the following command to detect WASM compatibility issues:
```bash
marimo check <notebook.py> --select MW --format json
```

### Error Codes:
- **`MW001` (incompatible-import)**:
  Detects standard Python modules unsupported or crippled in Pyodide:
  - `subprocess`, `pdb`, `curses`, `tkinter`, `fcntl`, `termios`, `readline`, `resource`, `dbm`.
  - Multiprocessing primitives requiring native synchronization, shared memory, pipes, or forking (`Lock`, `Condition`, `Semaphore`, `Barrier`, `Manager`, `Pipe`, `shared_memory`).
  - *Allowed*: `Process`, `Queue`, `SimpleQueue`, `Pool`, `ProcessPoolExecutor` (run on a single-threaded cooperative adapter).
- **`MW002` (unsafe-system-call)**:
  OS calls that fail in the browser:
  - `os.system()`, `os.fork()`, `signal.signal()`, `breakpoint()`.
- **`MW003` (incompatible-package)**:
  Checks whether packages declared in PEP 723 metadata have WASM-compatible wheels on PyPI.

---

## 2. WASM Environment Limits

1. **RAM Ceiling**: Hard **2GB** limit (due to 32-bit browser WASM architecture). Do not load models or datasets exceeding this limit.
2. **Filesystem**: Pyodide runs on MEMFS (virtual in-memory filesystem). It cannot read absolute paths from the user's local machine (`/home/...`, `C:\...`).
3. **Network**: All HTTP requests from Pyodide go through the browser's Fetch API, so **target servers must support CORS** (Cross-Origin Resource Sharing).
4. **Concurrency**: No native OS threads; all execution runs cooperatively on a single thread.

---

## 3. Escape Hatches

If a notebook requires heavy libraries without WASM wheels (e.g., PyTorch, JAX, native C++ extensions):

### Option 1: Precomputing & Caching Results
Restrict the heavy dependency to non-emscripten platforms:
```python
# /// script
# dependencies = [
#     "marimo",
#     "torch; sys_platform != 'emscripten'",
# ]
# [tool.marimo.runtime]
# cache_cells = true
# ///
```
Then export HTML-WASM with `--execute` on a server:
```bash
marimo export html-wasm notebook.py -o dist/ --execute
```
In the browser, the notebook reads the precomputed cached results without importing or executing that package.

### Option 2: Lightweight Web Runtimes
Use WASM-compatible runtimes such as **ONNX Runtime Web** (`moutils.onnx.OnnxRuntime`) to run inference directly in the browser instead of loading full PyTorch.

# Molab: Cloud Workspace, Sharing & Badges

## 1. Introduction to molab

**molab** ([molab.marimo.io](https://molab.marimo.io/) or [molab.new](https://molab.new)) is the cloud platform for marimo:
- Runs directly in the cloud with zero local setup.
- Provides free GPU/CPU runtimes with popular AI/ML/Data Science libraries preinstalled.
- Two-way GitHub integration (repository mirroring, branch tracking).
- Supports static previews and client-side execution via Pyodide/WebAssembly directly in the browser without a backend server.

---

## 2. Molab URL Structure

Official URL format pointing to a GitHub-hosted notebook:
```
https://molab.marimo.io/github/{owner}/{repo}/blob/{branch}/{path_to_notebook}
```

Example:
`https://molab.marimo.io/github/marimo-team/examples/blob/main/charts/altair.py`

### The `/wasm` Suffix Rule:
- **Cloud Backend Mode (default)**: No `/wasm` suffix. When clicked, molab provisions a cloud server kernel to run the code.
- **Client-side WASM Mode**: Append `/wasm` to the URL:
  `https://molab.marimo.io/github/{owner}/{repo}/blob/{branch}/{path_to_notebook}/wasm`
  *Mandatory* when migrating legacy `marimo.app/...` links to preserve client-side browser execution.

---

## 3. "Open in molab" Badge Standards

Molab badges are used in `README.md`, Sphinx/MkDocs docs, blog posts, and websites:

### Markdown Format
```markdown
[![Open in molab](https://marimo.io/molab-shield.svg)](URL_MOLAB)
```

### HTML Format
```html
<a href="URL_MOLAB"><img src="https://marimo.io/molab-shield.svg" alt="Open in molab" /></a>
```

### Migrating & Updating Legacy Badges:
- Replace legacy `https://marimo.app/...` URLs with `https://molab.marimo.io/.../wasm`.
- Replace legacy icon `https://marimo.io/shield.svg` with `https://marimo.io/molab-shield.svg`.
- Update alt text to `Open in molab`.

---

## 4. Session Snapshots for Molab Previews

When a notebook is hosted on GitHub, molab can render an instant pre-rendered preview if exported session data is present in the repository.

Export session snapshot commands:
```bash
# Single notebook:
uvx marimo export session notebook.py

# Entire directory:
uvx marimo export session notebooks/ --sandbox --force-overwrite
```

### Key Flags:
- `--sandbox`: Executes the notebook in an isolated environment using PEP 723 dependencies.
- `--continue-on-error`: Continues exporting other notebooks if one fails.
- `--force-overwrite`: Overwrites existing snapshots even if unchanged.

---

## 5. Rules to Avoid Errors When Running Notebooks on Molab

When opening `.ipynb` or `.py` files on molab:
1. **No duplicate variable/import definitions across cells**: A module (such as `random`, `shutil`, `zipfile`, `sys`, `Path`) must only be imported in the initial setup cell. Re-importing it in a later cell causes molab to mark the earlier cell as "Cell not run", triggering cascading `NameError`s (e.g., `pd`, `torch`, `RESULTS_DIR` undefined).
2. **Dynamic paths**: Always probe candidate cloud container roots (`/marimo`, `/workspace`, `/content`, `Path.cwd()`).
3. **Dual-Mode Inference**: Always provide a fast benchmark/cached fallback (`RUN_LIVE_INFERENCE = False`) when GPU weights are not yet loaded.

---
name: smart-med-workflow
description: Standard workflow, dataset layout, model execution, and evaluation guidelines for the SMART-Med local multi-agent MedVQA project. Use whenever modifying src/ scripts, running benchmarks (Slake, VQA-RAD, PathQA, PMC-VQA), or working with MedVR-3K and Qwen3-VL-4B-Instruct.
---

# SMART-Med Development & Experiment Workflow

Standard guide for developing, preparing data, and running experiments on **SMART-Med** (fully local multi-agent MedVQA).

---

## 1. Environment & System Requirements
- **Python**: 3.10+
- **Hardware**: CUDA-enabled GPU (default backbone: `Qwen3-VL-4B-Instruct`).
- **Install dependencies** (from `SMART-Med/`):
  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  ```

---

## 2. Standard Dataset Layout (`DATA_ROOT`)
All datasets must be placed under `SMART-Med/dataset/` matching the layout expected by `src/dataset.py`:

- **MedVR-3K** (training set):
  ```bash
  hf download JayceonHo/MedVR-3K --repo-type dataset --local-dir dataset/MedVR-3K
  ```
  Includes: `sft.jsonl`, `sft_answer.jsonl`, `judge.jsonl`, `grpo.jsonl`, and `imgs/`.

- **Evaluation Benchmarks**:
  - `dataset/Slake/` (`train.jsonl`, `test.jsonl`, `raw_data/imgs/xmlabNNN/source.jpg`)
  - `dataset/VQA-RAD/` (`train.jsonl`, `test.jsonl`, `images/synpicXXXXX.jpg`)
  - `dataset/PathQA/` (`train.jsonl`, `test.jsonl`, `raw_data/images/{train,test,val}/*.jpg`)
  - `dataset/PMC-VQA/` (`train.jsonl`, `test.jsonl`, `images/PMCXXXXXXX_FigX.jpg`)

> **Note**: Never hardcode absolute paths. If image directory layouts differ from defaults, configure `DATA_ROOT` or `create_question()` in `src/dataset.py`.

---

## 3. Running Experiments & Baselines (`src/`)
Run directly from the `SMART-Med/` root directory:

```bash
# Main SMART-Med method (with LoRA)
python src/smart_agent.py --dataset Slake --size 200 --repeat 5 --lora /path/to/lora

# Single-agent baseline (Single-VLM)
python src/single_agent.py --dataset VQA-RAD --model 4B-Instruct

# Always-on multi-agent baseline
python src/dense_agent.py --dataset PMC-VQA --answer free
```

---

## 4. Molab / Marimo Notebook Pipelines (`notebooks/`)
`.py` notebooks follow Marimo + PEP 723 (`# /// script`) standards for running on Molab or locally (`marimo edit` / `marimo run`).

1. **Training (`notebooks/training/`)**:
   - `train_1_judge_molab.py`: Stage 1 — SFT for the Judge model deciding when to collaborate.
   - `train_2_sft_molab.py`: Stage 2 — SFT for MedVQA answering.
   - `train_3_grpo_molab.py`: Stage 3 — GRPO optimization (with `scripts/plugin/medical_vqa_rewards.py`).
   - `train_sft_grpo_molab.py`: Combined SFT + GRPO pipeline.
2. **Feature Extraction & Verification (`notebooks/features/`)**:
   - `extract_features_qwen3_14b_molab.py`: Extracts medical visual features from `Slake`, `VQA-RAD`, and `PathQA` using `Qwen3-14B`, pushing raw cache to HF Hub (`HF_REPO_ID` in `.env`).
   - `postprocess_hf_features.py`: Zero-leakage CLI postprocessing script (fits synonym/canonicalization strictly on `train`, filters rare classes with `--min-freq 6`, exports JSONL/Parquet).
   - `evaluate_features_gemma4_12b_molab.py`: Verifies extracted feature quality using `Gemma4-12B`.
3. **Evaluation & RAG (`notebooks/eval/`)**:
   - `single_agent_medvr3k_molab.py`: Single-Agent evaluation on MedVR-3K.
   - `single_agent_open_ended_molab.py`: Open-ended question evaluation.
   - `rag_medvqa_qwen3_vl_4b_molab.py`: RAG MedVQA experiments combining extracted features with `Qwen3-VL-4B`.

### Output Directory Layout (`SMART-Med/outputs/`)
- `outputs/cache/`: Hugging Face download/verification caches (`hf_raw_cache/`, `hf_verify/`).
- `outputs/features/`: Postprocessed & verified features (`extracted_features_postprocessed/`, `gemma4_verified_features/`).
- `outputs/predictions/`: Evaluation predictions (`single_agent/`, `open_ended/`).

---

## 5. Code Modification Standards
1. **Reuse `src/my_utils.py`**: Use existing `MultiModalAgent`, `Agent`, prompt templates, and answer extraction helpers.
2. **Keep Inference Local-Only**: Do not add external cloud API dependencies to the inference flow. Only use `.env` (`HF_TOKEN`, `HF_REPO_ID`) for syncing datasets and feature caches with Hugging Face Hub.
3. **Follow Marimo/Molab Standards**: When editing `notebooks/*.py`, preserve PEP 723 headers and follow `.agents/rules/molab_execution_rules.md`.
4. **Verify After Editing**: Run the relevant script (or `marimo check <file>.py` / syntax & import checks) and observe actual results before reporting completion.

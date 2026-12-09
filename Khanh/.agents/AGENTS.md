# 🤖 Workspace Guidelines & Agent Standards (SMART-Med)

This document defines how AI agents work with, verify, and maintain the codebase in the **SMART-Med** project.

---

## 1. Project Goal & Context
- **Project**: **SMART-Med** — A fully local multi-agent system for **Medical Visual Question Answering (MedVQA)**, treating multi-agent collaboration as a *learnable decision* rather than always-on by default.
- **Backbone Model**: `Qwen3-VL-4B-Instruct` (supports local CUDA GPU execution with LoRA and VLM Reward).
- **Datasets & Evaluation Scope**:
  - Training set: **MedVR-3K** (`sft.jsonl`, `sft_answer.jsonl`, `judge.jsonl`, `grpo.jsonl`, `imgs/`).
  - Evaluation benchmarks: `Slake`, `VQA-RAD`, `PathQA`, `PMC-VQA`.

---

## 2. Mandatory Coding & Workflow Rules
1. **Stay Fully Local & Privacy-First**: Do not introduce external cloud inference API calls (OpenAI, Anthropic, etc.) into the core `SMART-Med` inference pipeline unless explicitly requested by the user.
2. **Follow `DATA_ROOT` Layout**: All image and annotation (`.jsonl`) paths must remain compatible with `src/dataset.py` (`./dataset/<Name>/`). Never hardcode personal machine absolute paths into production code.
3. **Reuse Existing Wrappers & Utilities**: Always reuse `MultiModalAgent`, `Agent`, prompt templates, and answer extraction helpers in `src/my_utils.py` instead of duplicating model-calling logic.
4. **Notebook / Molab Standards (when applicable)**: When creating or editing `.ipynb` / `.py` notebooks for **marimo / molab**, strictly follow [.agents/rules/molab_execution_rules.md](file:///home/mercury/SMART-Med/.agents/rules/molab_execution_rules.md) (single-cell variable/import definitions, AST/DAG checks, no cross-cell in-place mutation).
5. **Verify Before Reporting**: Only report tests or scripts as passing after executing them and observing actual output; never fabricate metrics or unverified paths.

---

## 3. Key Directory Map
- **Core Source (`SMART-Med/src/`)**:
  - `SMART-Med/src/smart_agent.py`: Main SMART-Med method.
  - `SMART-Med/src/single_agent.py`: Single-agent baseline (Single-VLM `Qwen3-VL`).
  - `SMART-Med/src/dense_agent.py`: Always-on multi-agent collaboration baseline.
  - `SMART-Med/src/dataset.py`: `load_data` / `create_question` loaders for benchmarks.
  - `SMART-Med/src/vlm_reward.py`: VLM reward model.
  - `SMART-Med/src/my_utils.py`: Model wrappers (`MultiModalAgent`, `Agent`), prompt templates, answer extraction.
- **Molab / Marimo Notebooks (`SMART-Med/notebooks/`)**:
  - `SMART-Med/notebooks/training/`: 3-stage training pipeline (`train_1_judge_molab.py`, `train_2_sft_molab.py`, `train_3_grpo_molab.py`, `train_sft_grpo_molab.py`).
  - `SMART-Med/notebooks/features/`: Feature extraction, zero-leakage postprocessing, and verification (`extract_features_qwen3_14b_molab.py`, `postprocess_hf_features.py`, `evaluate_features_gemma4_12b_molab.py`).
  - `SMART-Med/notebooks/eval/`: Single-agent, open-ended, and RAG MedVQA evaluation (`single_agent_medvr3k_molab.py`, `single_agent_open_ended_molab.py`, `rag_medvqa_qwen3_vl_4b_molab.py`).
- **Scripts & Artifacts**:
  - `SMART-Med/scripts/`: Training shell scripts (`sft_judge.sh`, `sft.sh`, `grpo.sh`), `prompt.txt`, and `plugin/medical_vqa_rewards.py`.
  - `SMART-Med/outputs/`: Experiment outputs (`cache/`, `predictions/`, `features/`).
  - `.env` (workspace root): Holds `HF_TOKEN`, `HF_REPO_ID` for syncing datasets/features with Hugging Face Hub (not used for cloud inference).
- **Agent Configuration (`.agents/`)**:
  - `.agents/rules/molab_execution_rules.md`: Technical rules for running notebooks on Molab/Marimo.
  - `.agents/skills/smart-med-workflow/`: Development, experiment, and evaluation workflow skill for SMART-Med.
  - `.agents/skills/marimo-molab/`: Standard skill for reactive Python notebooks with marimo & molab.

# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "torch>=2.6.0",
#     "transformers>=4.57.0",
#     "modelscope>=1.37.1",
#     "peft>=0.14.0",
#     "accelerate",
#     "qwen-vl-utils==0.0.14",
#     "pillow>=10.4.0",
#     "huggingface_hub",
#     "datasets",
#     "python-dotenv",
#     "pandas",
#     "pyarrow",
# ]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    os.environ["USE_TRITON_FP8"] = "0"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import gc
    import hashlib
    import json
    import random
    import re
    import subprocess
    import sys
    import time
    import zipfile
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import torch
    from datasets import load_dataset
    from dotenv import dotenv_values
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from PIL import Image

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    REPO_DIR = Path(__file__).resolve().parent

    _src_dir = str(REPO_DIR)
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)

    import types as _types
    _embedded_sources = {'sft_protocol': '"""Shared, dependency-free answer protocol for mixed MedVQA SFT and '
                     'evaluation."""\n'
                     '\n'
                     'import re\n'
                     'import html\n'
                     '\n'
                     'SYSTEM_PROMPT = (\n'
                     '    "You are a professional and experienced medical expert. "\n'
                     '    "Please analyze the given image to answer the question."\n'
                     ')\n'
                     '\n'
                     '\n'
                     'def answer_prompt(question: str, answer_type: str) -> str:\n'
                     '    return (\n'
                     '        f"Answer the following {answer_type} question using the medical '
                     'image.\\n"\n'
                     '        f"{question}\\n"\n'
                     '        "Return only <answer>YOUR ANSWER</answer>. For free-form questions, "\n'
                     '        "give a concise, specific medical answer. Use YES/NO or one option '
                     'letter "\n'
                     '        "when requested. Do not add an explanation inside the answer."\n'
                     '    )\n'
                     '\n'
                     '\n'
                     'def parse_assessment(text: str) -> tuple[str, str]:\n'
                     '    """Parse the two fields independently; absent certainty must not erase an '
                     'answer."""\n'
                     '    answer = re.search(r"<answer>\\s*(.*?)\\s*</answer>", text or "", re.S | '
                     're.I)\n'
                     '    certainty = re.search(r"<certainty>\\s*(.*?)\\s*</certainty>", text or "", '
                     're.S | re.I)\n'
                     '    return (\n'
                     '        html.unescape(answer.group(1).strip()) if answer else "N/A",\n'
                     '        certainty.group(1).strip().upper() if certainty else "UNKNOWN",\n'
                     '    )\n',
     'dataset': 'import json\n'
                'import os\n'
                'from pathlib import Path\n'
                '\n'
                '_FOLDER = Path(__file__).resolve().parent\n'
                'DATA_ROOT = os.environ.get("SMART_MED_DATA_ROOT") or str(next(\n'
                '    (parent / "dataset" for parent in (_FOLDER, *_FOLDER.parents)\n'
                '     if (parent / "dataset" / "Slake" / "test.jsonl").is_file()),\n'
                '    _FOLDER / "dataset",\n'
                '))\n'
                '\n'
                'def load_data(dataset, mode="test"):\n'
                "    path = f'{DATA_ROOT}/{dataset}/{mode}.jsonl'\n"
                '    qa = []\n'
                "    with open(path, 'r') as file:\n"
                '        for line in file:\n'
                '            qa.append(json.loads(line))\n'
                '    return qa\n'
                '\n'
                'def create_question(sample, dataset, mode="test", answer="MC"):\n'
                '    if mode not in ["test", "train"]:\n'
                '        question = sample["question"]\n'
                '        img_path = sample["image_path"]\n'
                '        label = sample["label"]\n'
                '        answer_type = "free-form"\n'
                '        return question, img_path, label, answer_type\n'
                '    question, img_path, label = None, None, None\n'
                '    answer_type = None\n'
                '    root = DATA_ROOT\n'
                '    if dataset == "PathQA": # only yes/no question can be exactly evalauted\n'
                '        if answer == "MC" and sample["answer_type"] == "yes/no":\n'
                '            question = sample["sent"]\n'
                '            answer_type = "YES/NO"\n'
                '        elif answer != "MC" and sample["answer_type"] != "yes/no":\n'
                '            question = sample["sent"]\n'
                '            answer_type = "Free-form"\n'
                '        img_path = f"{root}/PathQA/raw_data/images/{mode}/" + sample["img_id"] + '
                '".jpg"\n'
                '        label = list(sample["label"].keys())[0].upper()\n'
                '    elif dataset == "VQA-RAD":\n'
                '        if answer=="MC" and sample["answer_type"] == "CLOSED" and '
                'sample["answer"].upper() in ["YES", "NO"]:\n'
                '            question = sample["question"]\n'
                '            answer_type = "YES/NO"\n'
                '        elif answer != "MC" and sample["answer"].upper() not in ["YES", "NO"]:\n'
                '            question = sample["question"]\n'
                '            answer_type = "Free-form"\n'
                '        img_path = f"{root}/VQA-RAD/images/" + sample["image_name"]\n'
                '        label = sample["answer"].upper()\n'
                '    elif dataset == "Slake":\n'
                '        if answer=="MC" and sample["answer_type"] == "CLOSED" and sample["base_type"] '
                '== "vqa" and sample["answer"].upper() in ("YES", "NO"):\n'
                '            question = sample["question"]\n'
                '            answer_type = "YES/NO"\n'
                '        elif answer != "MC" and sample["answer"].upper() not in ("YES", "NO"):\n'
                '            question = sample["question"]\n'
                '            answer_type = "Free-form"\n'
                '        img_path = f"{root}/Slake/raw_data/imgs/" + sample["img_name"]\n'
                '        label = sample["answer"].upper()\n'
                '    elif dataset == "PMC-VQA":\n'
                '        question = sample["question"]\n'
                '        img_id = sample["img_id"]\n'
                '        img_path = img_id if os.path.isabs(img_id) else f"{root}/PMC-VQA/images/" + '
                'img_id\n'
                '        if not os.path.exists(img_path):\n'
                '            basename = os.path.basename(img_id)\n'
                '            img_path = next(\n'
                '                (c for c in (\n'
                '                    os.path.join(root, "PMC-VQA", "images", basename),\n'
                '                    os.path.join(root, "MedVR-3K", "imgs", basename),\n'
                '                ) if os.path.exists(c)),\n'
                '                None,\n'
                '            )\n'
                '        if img_path is None:\n'
                '            question = None\n'
                '        label = sample["label"].upper()\n'
                '        answer_type = "A/B/C/D"\n'
                '    return question, img_path, label, answer_type',
     'my_utils': 'import re\n'
                 'import json\n'
                 'import textwrap\n'
                 'import torch\n'
                 'from modelscope import Qwen3VLForConditionalGeneration, AutoProcessor\n'
                 'from peft import PeftModel\n'
                 '\n'
                 'def _patch_vl_model(module):\n'
                 '    import types\n'
                 "    if hasattr(module, 'get_placeholder_mask'):\n"
                 '        def patched_get_placeholder_mask(self, input_ids, inputs_embeds, '
                 'image_features=None, video_features=None):\n'
                 '            if input_ids is None:\n'
                 '                return None, None\n'
                 '            special_image_mask = input_ids == self.config.image_token_id\n'
                 '            special_video_mask = input_ids == self.config.video_token_id\n'
                 '            special_image_mask = '
                 'special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)\n'
                 '            special_video_mask = '
                 'special_video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)\n'
                 '            return special_image_mask, special_video_mask\n'
                 '        module.get_placeholder_mask = types.MethodType(patched_get_placeholder_mask, '
                 'module)\n'
                 '    for name, child in module.named_children():\n'
                 '        _patch_vl_model(child)\n'
                 '\n'
                 'class MultiModalAgent:\n'
                 '    def __init__(self, ckpt="Qwen/Qwen3-VL-2B-Instruct", system_prompt=None, '
                 'lora=None):\n'
                 '        # Load the base model identically with or without LoRA, so the two\n'
                 '        # settings differ only by the adapter.\n'
                 '        model = Qwen3VLForConditionalGeneration.from_pretrained(\n'
                 '            ckpt, dtype="auto", device_map="cuda:0", attn_implementation="sdpa")\n'
                 '        _patch_vl_model(model.model)\n'
                 '        if lora:\n'
                 '            print("Loading LoRA adapter...")\n'
                 '            self.agent = PeftModel.from_pretrained(model, lora, torch_dtype="auto")\n'
                 '            try:\n'
                 '                self.processor = AutoProcessor.from_pretrained(lora)\n'
                 '            except Exception:\n'
                 '                self.processor = AutoProcessor.from_pretrained(ckpt)\n'
                 '        else:\n'
                 '            self.agent = model\n'
                 '            self.processor = AutoProcessor.from_pretrained(ckpt)\n'
                 '        self.system_prompt = "You are a professional and experienced medical expert. '
                 'Please analyze the given image to answer the question." if system_prompt == None '
                 'else system_prompt\n'
                 '    \n'
                 '    def chat(self, question, image, system_prompt=None, role=None, expert=None, '
                 'report=None, role_description=None, answer_type=None, initial_assessment=None):\n'
                 '        max_new_tokens = 512\n'
                 '        if role == "router":\n'
                 '            text = apply_router_template(question)\n'
                 '            system_prompt = "You are a medical resource allocation router. Your task '
                 'is to allocate the medical question to the most appropriate specialist agents '
                 'efficiently and effectively."\n'
                 '        elif role == "specialist":\n'
                 '            system_prompt = f"Your role is {expert}.\\n"\n'
                 '            if role_description and role_description != "":\n'
                 '                system_prompt += f"Your task: {role_description}."\n'
                 '            system_prompt += "\\n Please analyze the given image to answer the '
                 'question."\n'
                 '            text = apply_specialist_template(question, answer_type=answer_type)\n'
                 '            max_new_tokens = 1024\n'
                 '        elif role == "moderator":\n'
                 '            system_prompt = "You are a medical assistant who excels at summarizing '
                 'and synthesizing based on multiple experts from various domain experts."\n'
                 '            text = apply_moderator_template(question, report=report, '
                 'answer_type=answer_type, initial_assessment=initial_assessment)\n'
                 '            max_new_tokens = 1024\n'
                 '        else:\n'
                 '            text = question\n'
                 '        messages = [\n'
                 '            {"role": "system","content": [{"type": "text","text": self.system_prompt '
                 'if system_prompt is None else system_prompt}]},\n'
                 '            {"role": "user", "content": [{"type": "image", "image": image}, {"type": '
                 '"text", "text": text}]}\n'
                 '        ]\n'
                 '\n'
                 '        inputs = self.processor.apply_chat_template(messages, tokenize=True, '
                 'add_generation_prompt=True, return_dict=True)\n'
                 '        device = next(self.agent.parameters()).device\n'
                 '        processed_inputs = {}\n'
                 '        for k, v in inputs.items():\n'
                 "            if k in ('pixel_values', 'image_grid_thw'):\n"
                 "                processed_inputs[k] = v.to(device) if hasattr(v, 'to') else v\n"
                 '            elif isinstance(v, list):\n'
                 '                if v and isinstance(v[0], list):\n'
                 '                    processed_inputs[k] = torch.tensor(v, dtype=torch.long, '
                 'device=device)\n'
                 '                else:\n'
                 '                    processed_inputs[k] = torch.tensor([v[0]] if v else [0], '
                 'dtype=torch.long, device=device)\n'
                 "            elif hasattr(v, 'to'):\n"
                 '                processed_inputs[k] = v.to(device)\n'
                 '        inputs = processed_inputs\n'
                 '        generated_ids = self.agent.generate(**inputs, '
                 'max_new_tokens=max_new_tokens)\n'
                 '        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in '
                 "zip(inputs['input_ids'], generated_ids)]\n"
                 '        output_text = self.processor.batch_decode(generated_ids_trimmed, '
                 'skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]\n'
                 '        return output_text\n'
                 '\n'
                 'def apply_router_template(question):\n'
                 '    return f"""Based on the given medical question, determine which specialist can '
                 'best answer this question: {question}.\\n\\nPlease choose from the following '
                 'specialists: Radiology, Pathology, Oncology, Dermatology, Ophthalmology, Cardiology, '
                 'Neurology, Pediatrics, Emergency Medicine, General Practice. Return the answer as: '
                 '<specialist>SPECIALIST NAME</specialist>."""\n'
                 '\n'
                 'def apply_specialist_template(question, answer_type):\n'
                 '    return f"""Analyze the provided image and answer this {answer_type} question: '
                 '<image> {question}.\\n## Instructions\\n1. You should thoroughly scan the image and '
                 'identify all visual elements relevant to the question (e.g., organs shown in the '
                 'image).\\n2. Your analysis must ground on the **evidence** you identified from the '
                 'image.\\n3. If the evidence is insufficient to draw a definite conclusion, respond '
                 '**To Be Confirmed**. 4. Please return the final answer only {answer_type}/To Be '
                 'Confirmed. \\n## Output Format\\n<think>YOUR ANALYSIS</think><answer>YOUR '
                 "ANSWER</answer>\\n## Example\\n<think>I'm not 100% sure for my analysis to this "
                 'medical image and the given question.</think><answer>To Be Confirmed</answer>"""\n'
                 '\n'
                 'def apply_moderator_template(question, report, answer_type, '
                 'initial_assessment=None):\n'
                 '    return f"""You are a medical assistant who excels at summarizing and '
                 'synthesizing based on multiple experts from various domain experts.\n'
                 'Given question: {question}\n'
                 "Initial assessment: {initial_assessment if initial_assessment else 'None'}\n"
                 'Expert reports: {report}\n'
                 'Please synthesize all expert opinions and provide a final answer in format: '
                 '<answer>YOUR FINAL ANSWER</answer>. The final answer must be a specific '
                 '{answer_type} value; do not use alternative labels such as TRUE, FALSE, CORRECT, or '
                 'INCORRECT."""\n'
                 '\n'
                 'def extract_answer(text, answer_type):\n'
                 '    answer_pattern = r"<answer>(.*?)</answer>"\n'
                 '    match = re.search(answer_pattern, text, re.DOTALL)\n'
                 '    if match:\n'
                 '        return match.group(1).strip().upper()\n'
                 '    return text.strip().upper() if text else ""\n'
                 '\n'
                 '\n'
                 'def extract_new_answer(text, answer_type):\n'
                 '    answer_pattern = r"<answer>(.*?)</answer>"\n'
                 '    certainty_pattern = r"<certainty>(.*?)</certainty>"\n'
                 '    answer_match = re.search(answer_pattern, text, re.DOTALL)\n'
                 '    certainty_match = re.search(certainty_pattern, text, re.DOTALL)\n'
                 '    if answer_match and certainty_match:\n'
                 '        return answer_match.group(1).strip(), certainty_match.group(1).strip()\n'
                 '    return "N/A", "UNCERTAIN"\n'
                 '\n'
                 '\n'
                 'def MultiAgentAggregation(agent, question, image, expert, answer_type,\n'
                 '                          role_descriptions=None, initial_assessment=None):\n'
                 '    """Specialist agents analyze the case, then a moderator synthesizes the '
                 'answer."""\n'
                 '    completions, expert_reports, expert_answers = [], [], []\n'
                 '    for i in range(len(expert)):\n'
                 '        role_desc = role_descriptions[i] if role_descriptions and i < '
                 'len(role_descriptions) else None\n'
                 '        completion = agent.chat(\n'
                 '            question, image, role="specialist", expert=expert[i],\n'
                 '            role_description=role_desc, answer_type=answer_type)\n'
                 '        expert_answers.append(extract_answer(completion, answer_type))\n'
                 '        completions.append(completion)\n'
                 '    for count, (e, r, c) in enumerate(zip(expert, role_descriptions, completions), '
                 '1):\n'
                 '        expert_reports.append(textwrap.dedent(f"""{count}. {e} ({r}): '
                 '{c}""").strip())\n'
                 '    syn_report = "\\n\\n".join(expert_reports)\n'
                 '    moderator_response = agent.chat(\n'
                 '        question, image, role="moderator", report=syn_report,\n'
                 '        answer_type=answer_type, initial_assessment=initial_assessment)\n'
                 '    return syn_report, moderator_response, expert_answers'}
    for _module_name, _module_source in _embedded_sources.items():
        _module = _types.ModuleType(_module_name)
        _module.__file__ = str(Path(__file__).resolve().parent / (_module_name + ".py"))
        sys.modules[_module_name] = _module
        exec(compile(_module_source, _module.__file__, "exec"), _module.__dict__)

    from sft_protocol import answer_prompt, parse_assessment
    from dataset import DATA_ROOT, create_question, load_data
    from my_utils import (
        MultiAgentAggregation, MultiModalAgent, apply_moderator_template,
        apply_router_template, apply_specialist_template, extract_answer, extract_new_answer,
    )

    _env_candidates = [
        *[parent / ".env" for parent in (REPO_DIR, *REPO_DIR.parents)],
        Path.cwd() / ".env",
        Path.cwd().parent / ".env",
        REPO_DIR / ".env",
        REPO_DIR.parent / ".env",
        Path("/marimo/.env"),
        Path("/workspace/.env"),
        Path("/content/.env"),
    ]
    _env_file = next((p for p in _env_candidates if p.exists()), None)
    _parsed_env = dotenv_values(_env_file) if _env_file else {}

    ENV_DEFAULTS = {
        "ENV_PATH": str(_env_file) if _env_file else "",
        "HF_TOKEN": str(_parsed_env.get("HF_TOKEN") or os.environ.get("HF_TOKEN") or ""),
        "HF_UN": str(_parsed_env.get("HF_UN") or os.environ.get("HF_UN") or "HLDKNotFound"),
    }

    BASE_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
    MAX_SPECIALISTS = 3  # Paper Appendix A: maximum number of specialists = 3

    # Paper Benchmarks (display name -> local folder name in src/dataset.py)
    BENCHMARKS = [
        ("Slake", "Slake"),
        ("PathVQA", "PathQA"),
        ("VQA-RAD", "VQA-RAD"),
        ("PMC-VQA", "PMC-VQA"),
    ]

    SYSTEM_PROMPT = (
        "You are a professional and experienced medical expert. "
        "Please analyze the given image to answer the question."
    )

    def smart_med_template(question: str, answer_type: str) -> str:
        """Prompt template from src/smart_agent.py for uncertainty-aware initial assessment."""
        return f"""
Analyze the provided medical image and answer the following {answer_type} question: <image> {question}

## Instructions
1. **Visual Analysis**: Thoroughly examine the image and identify all anatomical structures, abnormalities, or features relevant to the question.
2. **Evidence-Based Reasoning**: Base your conclusion strictly on the visual evidence. Cite specific observations that support your analysis.
3. **Uncertainty Annotation**: If the evidence is genuinely ambiguous or critical features are obscured, return UNCERTAIN in your response.
## Output Format
<reason>[Your visual analysis citing specific evidence]</reason><certainty>[CERTAIN/UNCERTAIN]</certainty><answer>[Your definitive best-effort answer: {answer_type}]</answer>
·
## Examples

**High Confidence Case:**
<reason>The CT slice clearly shows a hyperdense, well-circumscribed lesion in the right lung base with characteristics typical of a hamartoma.</reason><certainty>CERTAIN</certainty><answer>Benign</answer>

**Low Confidence Case:**
<reason>The image shows a possible mass in the mediastinum, but the slice level appears to be above the cardiac silhouette and the structure boundaries are poorly defined due to motion artifact.</reason><certainty>UNCERTAIN</certainty><answer>Malignant</answer>

## Critical Rules
1. The `<certainty>` tag MUST be either `CERTAIN` or `UNCERTAIN` (no other values allowed).
2. The `<answer>` tag MUST always contain a specific {answer_type} value, regardless of certainty level.
"""

    def find_latest_sft_checkpoint(repo_dir: Path) -> Path | None:
        """Locate the latest SFT LoRA checkpoint produced by sft_paper_molab.py."""
        for root in (repo_dir / "output" / "sft_paper", repo_dir / "output" / "sft"):
            if not root.exists():
                continue
            ckpts = []
            for p in root.rglob("checkpoint-*"):
                if p.is_dir() and (p / "adapter_config.json").exists():
                    m = re.search(r"checkpoint-(\d+)$", p.name)
                    step = int(m.group(1)) if m else 0
                    ckpts.append((p.stat().st_mtime, step, p))
            if ckpts:
                ckpts.sort(key=lambda x: (x[0], x[1]))
                return ckpts[-1][2]
        return None

    def resolve_lora_spec(spec: str, cache_root: Path, token: str) -> str | None:
        """Resolve local LoRA directory or download a HuggingFace LoRA adapter repo locally."""
        clean = spec.strip()
        if not clean:
            return None
        for candidate in (Path(clean), REPO_DIR / clean, REPO_DIR.parent / clean):
            if candidate.exists():
                resolved = candidate.resolve()
                if (resolved / "adapter_config.json").exists():
                    return str(resolved)
                nested = []
                for p in resolved.rglob("checkpoint-*"):
                    if p.is_dir() and (p / "adapter_config.json").exists():
                        m = re.search(r"checkpoint-(\d+)$", p.name)
                        nested.append((p.stat().st_mtime, int(m.group(1)) if m else 0, p))
                if nested:
                    nested.sort(key=lambda x: (x[0], x[1]))
                    return str(nested[-1][2])
                return str(resolved)

        target_dir = cache_root / clean.replace("/", "__")
        target_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=clean,
            repo_type="model",
            local_dir=str(target_dir),
            allow_patterns=["*.json", "adapter_model.safetensors", "*.model", "*.txt", "*.jinja"],
            token=token or None,
        )
        return str(target_dir)

    _LEADING_LETTER = re.compile(r"^([A-D])(?:\s*[:.)\],]|$)")
    _YES_RE = re.compile(r"^(?:YES|Y)\b")
    _NO_RE = re.compile(r"^(?:NO|N)\b")

    def normalize_mc_answer(pred: str, answer_type: str) -> str:
        """Normalize multiple-choice predictions to match YES/NO or A/B/C/D ground-truth labels."""
        s = str(pred or "").strip().strip("*_`\"' \t\r\n").upper()
        if not s:
            return ""
        if answer_type == "YES/NO":
            if _YES_RE.match(s):
                return "YES"
            if _NO_RE.match(s):
                return "NO"
            return s
        if answer_type == "A/B/C/D":
            m = _LEADING_LETTER.match(s)
            if m:
                return m.group(1)
        return s

    return (
        answer_prompt,
        parse_assessment,
        hashlib,
        json,
        random,
        DATA_ROOT,
        BASE_MODEL_ID,
        BENCHMARKS,
        ENV_DEFAULTS,
        HfApi,
        Image,
        MAX_SPECIALISTS,
        MultiAgentAggregation,
        MultiModalAgent,
        Path,
        REPO_DIR,
        SYSTEM_PROMPT,
        apply_moderator_template,
        apply_router_template,
        apply_specialist_template,
        create_question,
        extract_answer,
        extract_new_answer,
        find_latest_sft_checkpoint,
        gc,
        hf_hub_download,
        load_data,
        load_dataset,
        mo,
        normalize_mc_answer,
        os,
        pd,
        re,
        resolve_lora_spec,
        smart_med_template,
        snapshot_download,
        time,
        torch,
        zipfile,
    )


@app.cell
def _(
    BASE_MODEL_ID,
    BENCHMARKS,
    ENV_DEFAULTS,
    REPO_DIR,
    find_latest_sft_checkpoint,
    mo,
    torch,
):
    _gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (No CUDA)"
    _vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    _local_ckpt = find_latest_sft_checkpoint(REPO_DIR)
    _default_lora = (
        f"{ENV_DEFAULTS['HF_UN']}/SMART-Med-Qwen3-VL-4B-SFT-v2"
        if ENV_DEFAULTS["HF_UN"]
        else (str(_local_ckpt) if _local_ckpt else "")
    )

    hf_token_input = mo.ui.text(
        value=ENV_DEFAULTS["HF_TOKEN"],
        kind="password",
        label="HF_TOKEN (from .env, for gated/private repos)",
        placeholder="hf_...",
    )
    lora_source_input = mo.ui.text(
        value=_default_lora,
        label="SFT LoRA Adapter (HF repo ID or local checkpoint path; leave blank for zero-shot Pre-GRPO)",
        placeholder="username/SMART-Med-Qwen3-VL-4B-SFT-v2 or ./output/sft_paper/.../checkpoint-xxx",
    )
    eval_mode_input = mo.ui.dropdown(
        options=[
            "SMART-Med Selective Routing (Paper Method)",
            "Single-Agent Direct (SFT Backbone Only)",
        ],
        value="Single-Agent Direct (SFT Backbone Only)",
        label="Evaluation Mode",
    )
    paired_eval_input = mo.ui.switch(value=True, label="Compare base/SFT in both direct and routed modes")
    question_scope_input = mo.ui.dropdown(
        options=[
            "Both MC & FF (Paper Table 1)",
            "MC Only (Multiple-Choice / YES-NO / A-B-C-D)",
            "FF Only (Free-Form Open-Ended)",
        ],
        value="Both MC & FF (Paper Table 1)",
        label="Question Scope",
    )
    datasets_selected = mo.ui.multiselect(
        options=[disp for disp, _ in BENCHMARKS],
        value=[disp for disp, _ in BENCHMARKS],
        label="Test Benchmarks (Paper Section 4.1)",
    )
    sample_limit = mo.ui.number(
        start=0,
        stop=20000,
        value=200,
        step=50,
        label="Samples per Dataset per Repeat (src/smart_agent.py default: 200; 0 = full test set)",
    )
    repeat_count = mo.ui.number(
        start=1,
        stop=10,
        value=1,
        step=1,
        label="Repeated generations on the same fixed sample (greedy decoding)",
    )
    batch_size_input = mo.ui.number(
        start=1,
        stop=256,
        value=64,
        step=1,
        label="Initial Assessment Batch Size",
    )
    push_eval_to_hf = mo.ui.switch(
        value=True,
        label="Push Generated Predictions to HF Dataset (handoff for the judge notebook)",
    )
    eval_hf_repo_input = mo.ui.text(
        value=f"{ENV_DEFAULTS['HF_UN'] or 'HLDKNotFound'}/smart-med-sft-eval-v2",
        label="Target Public HF Dataset Repo",
        full_width=True,
    )
    start_eval_btn = mo.ui.run_button(label="🚀 Run Paper Test Evaluation (Generate Answers)")

    mo.vstack(
        [
            mo.md(
                f"## SMART-Med — SFT Paper Test Evaluation (Answer Generation)\n"
                f"- **Backbone:** `{BASE_MODEL_ID}` | **GPU:** `{_gpu_name}` (`{_vram_gb} GB VRAM`)\n"
                f"- **Protocol (Paper Sec 4.1 & Appendix A):** Generates **MC** and **FF** answers across "
                f"**Slake, PathVQA, VQA-RAD, PMC-VQA** (`1` greedy pass over `200` seeded random samples/task by default).\n"
                f"- **This notebook only generates answers.** Scoring/judging (FF semantic correctness, "
                f"paper baseline comparison, calibration tables) is done afterwards by "
                f"`judging_molab.py`, which reads the raw prediction Parquets from the "
                f"HF dataset repo below."
            ),
            mo.hstack([hf_token_input, lora_source_input], wrap=True),
            mo.hstack([eval_mode_input, paired_eval_input, question_scope_input, datasets_selected], wrap=True),
            mo.hstack([sample_limit, repeat_count, batch_size_input], wrap=True),
            mo.hstack([push_eval_to_hf, eval_hf_repo_input], wrap=True),
            start_eval_btn,
        ]
    )
    return (
        batch_size_input,
        datasets_selected,
        eval_hf_repo_input,
        eval_mode_input,
        paired_eval_input,
        hf_token_input,
        lora_source_input,
        push_eval_to_hf,
        question_scope_input,
        repeat_count,
        sample_limit,
        start_eval_btn,
    )


@app.cell
def _(
    DATA_ROOT,
    Path,
    random,
    json,
    hashlib,
    BENCHMARKS,
    REPO_DIR,
    create_question,
    datasets_selected,
    hf_hub_download,
    hf_token_input,
    load_data,
    load_dataset,
    mo,
    os,
    pd,
    question_scope_input,
    sample_limit,
    start_eval_btn,
    zipfile,
):
    _is_script = mo.app_meta().mode == "script"
    mo.stop(
        not _is_script and not start_eval_btn.value,
        mo.md("⏳ Configure the SFT LoRA path and evaluation settings above, then click **🚀 Run Paper Test Evaluation (Generate Answers)**."),
    )
    mo.stop(not datasets_selected.value, mo.md("⚠️ Please select at least one benchmark dataset."))

    if hf_token_input.value.strip():
        os.environ["HF_TOKEN"] = hf_token_input.value.strip()
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token_input.value.strip()

    _data_root = Path(DATA_ROOT)
    _data_root.mkdir(parents=True, exist_ok=True)
    _limit = int(sample_limit.value)
    _scope = question_scope_input.value
    _want_mc = "Both" in _scope or "MC Only" in _scope
    _want_ff = "Both" in _scope or "FF Only" in _scope

    _local_name_map = dict(BENCHMARKS)

    def _save_pil(img_obj, out_path) -> str:
        # Always overwrite: index-keyed filenames must never reuse stale images
        # if the HF dataset row order or source changes between runs.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img_obj.convert("RGB").save(out_path, format="JPEG")
        return str(out_path)

    def _try_load_local(display_name: str, answer_mode: str) -> list[dict] | None:
        _ds_key = _local_name_map[display_name]
        _test_jsonl = _data_root / _ds_key / "test.jsonl"
        if not _test_jsonl.exists():
            return None
        _raw_rows = load_data(_ds_key, "test")
        _rows = []
        for _idx, _item in enumerate(_raw_rows):
            _q, _img_path, _label, _atype = create_question(_item, _ds_key, "test", answer_mode)
            if _q is None or not _img_path or not os.path.exists(_img_path):
                continue
            _rows.append(
                {
                    "index": _idx,
                    "dataset": display_name,
                    "task": "MC" if answer_mode == "MC" else "FF",
                    "answer_type": _atype,
                    "source": f"local ({_ds_key}/test.jsonl)",
                    "image_path": _img_path,
                    "question": _q,
                    "ground_truth_label": str(_label).strip().upper(),
                    "ground_truth_raw": str(_label).strip(),
                }
            )
        return _rows if _rows else None

    def _load_hf_pil(display_name: str, hf_repo: str, answer_mode: str) -> list[dict]:
        _ds_key = _local_name_map[display_name]
        _ds = load_dataset(hf_repo, split="test", token=hf_token_input.value.strip() or None)
        _img_dir = _data_root / _ds_key / "test_images"
        _rows = []
        for _idx, _item in enumerate(_ds):
            _ans = str(_item.get("answer", "")).strip()
            _ans_upper = _ans.upper()
            _is_yn = _ans_upper in ("YES", "NO")
            if answer_mode == "MC" and not _is_yn:
                continue
            if answer_mode != "MC" and (not _ans or _is_yn):
                continue
            _q = str(_item.get("question", "")).strip()
            _img_obj = _item.get("image")
            if not _q or _img_obj is None:
                continue
            _img_path = _save_pil(_img_obj, _img_dir / f"test_{_idx:05d}.jpg")
            _rows.append(
                {
                    "index": _idx,
                    "dataset": display_name,
                    "task": "MC" if answer_mode == "MC" else "FF",
                    "answer_type": "YES/NO" if _is_yn else "Free-form",
                    "source": f"hf ({hf_repo})",
                    "image_path": _img_path,
                    "question": _q,
                    "ground_truth_label": _ans_upper,
                    "ground_truth_raw": _ans,
                }
            )
        return _rows

    def _load_hf_pmc_vqa() -> list[dict]:
        _pmc_dir = _data_root / "PMC-VQA"
        _pmc_dir.mkdir(parents=True, exist_ok=True)
        _token = hf_token_input.value.strip() or None
        _csv_path = hf_hub_download(
            repo_id="RadGenome/PMC-VQA",
            filename="test_clean.csv",
            repo_type="dataset",
            local_dir=str(_pmc_dir),
            token=_token,
        )
        _img_root = _pmc_dir / "images"
        if not _img_root.exists() or not any(_img_root.rglob("*.jpg")):
            for _zip_name in ("images.zip", "images_2.zip"):
                try:
                    _zp = hf_hub_download(
                        repo_id="RadGenome/PMC-VQA",
                        filename=_zip_name,
                        repo_type="dataset",
                        local_dir=str(_pmc_dir),
                        token=_token,
                    )
                    with zipfile.ZipFile(_zp, "r") as _zf:
                        _zf.extractall(_pmc_dir)
                except Exception:
                    pass

        _img_lookup = {p.name: str(p) for p in _pmc_dir.rglob("*.jpg")}
        _df = pd.read_csv(_csv_path)
        _rows = []
        for _idx, _r in _df.iterrows():
            _fig = str(_r.get("Figure_path", "")).strip()
            _img_path = _img_lookup.get(_fig)
            if not _img_path:
                continue
            _q_raw = str(_r.get("Question", "")).strip()
            _choices = "\n".join(
                str(_r.get(c, "")).strip()
                for c in ("Choice A", "Choice B", "Choice C", "Choice D")
                if pd.notna(_r.get(c))
            )
            _q = f"{_q_raw}\n{_choices}".strip()
            _label = str(_r.get("Answer_label", "")).strip().upper()
            _ans_text = str(_r.get("Answer", "")).strip()
            _rows.append(
                {
                    "index": int(_idx),
                    "dataset": "PMC-VQA",
                    "task": "MC",
                    "answer_type": "A/B/C/D",
                    "source": "hf (RadGenome/PMC-VQA)",
                    "image_path": _img_path,
                    "question": _q,
                    "ground_truth_label": _label,
                    "ground_truth_raw": f"{_label}: {_ans_text}",
                }
            )
        return _rows

    _hf_map = {
        "Slake": "mdwiratathya/SLAKE-vqa-english",
        "VQA-RAD": "flaviagiammarino/vqa-rad",
        "PathVQA": "flaviagiammarino/path-vqa",
    }

    eval_tasks = {}
    _info_rows = []
    _hf_mc_fallback = []
    for _disp in datasets_selected.value:
        if _want_mc:
            _mc_rows = _try_load_local(_disp, "MC")
            if _mc_rows is None:
                _mc_rows = _load_hf_pmc_vqa() if _disp == "PMC-VQA" else _load_hf_pil(_disp, _hf_map[_disp], "MC")
                if _disp != "PMC-VQA":
                    _hf_mc_fallback.append(_disp)
            eval_tasks[(_disp, "MC")] = _mc_rows
            _info_rows.append(
                {
                    "Dataset": _disp,
                    "Task": "MC",
                    "Samples": len(_mc_rows),
                    "Source": _mc_rows[0]["source"] if _mc_rows else "N/A",
                }
            )
        if _want_ff and _disp != "PMC-VQA":
            _ff_rows = _try_load_local(_disp, "Free-form")
            if _ff_rows is None:
                _ff_rows = _load_hf_pil(_disp, _hf_map[_disp], "Free-form")
            eval_tasks[(_disp, "FF")] = _ff_rows
            _info_rows.append(
                {
                    "Dataset": _disp,
                    "Task": "FF",
                    "Samples": len(_ff_rows),
                    "Source": _ff_rows[0]["source"] if _ff_rows else "N/A",
                }
            )

    for _key, _eligible in list(eval_tasks.items()):
        _rng = random.Random(42 + sum(ord(_c) for _c in "/".join(_key)))
        _selected = _rng.sample(_eligible, min(_limit, len(_eligible))) if _limit > 0 else list(_eligible)
        for _sample in _selected:
            _sample["image_sha256"] = hashlib.sha256(Path(_sample["image_path"]).read_bytes()).hexdigest()
            _sample["sample_id"] = hashlib.sha256(json.dumps(
                [_sample["dataset"], _sample["task"], _sample["index"], _sample["question"], _sample["image_sha256"]],
                ensure_ascii=False,
            ).encode()).hexdigest()
        eval_tasks[_key] = _selected
    for _info in _info_rows:
        _info["Samples"] = len(eval_tasks[(_info["Dataset"], _info["Task"])])

    _fallback_warn = (
        mo.md(
            "⚠️ **HF fallback used for MC on: "
            f"{', '.join(_hf_mc_fallback)}** — local `test.jsonl` was missing, so the MC task only "
            "covers YES/NO questions (the HF datasets carry no A/B/C/D options). "
            "These MC numbers are **not comparable** to the paper's local-protocol MC results."
        )
        if _hf_mc_fallback
        else mo.md("")
    )

    mo.vstack(
        [
            mo.md("### Prepared Test Evaluation Tasks"),
            mo.ui.table(pd.DataFrame(_info_rows)),
            _fallback_warn,
        ]
    )
    return (eval_tasks,)


@app.cell
def _(
    json,
    parse_assessment,
    answer_prompt,
    paired_eval_input,
    BASE_MODEL_ID,
    Image,
    MAX_SPECIALISTS,
    MultiAgentAggregation,
    MultiModalAgent,
    REPO_DIR,
    SYSTEM_PROMPT,
    apply_moderator_template,
    apply_router_template,
    apply_specialist_template,
    batch_size_input,
    eval_mode_input,
    eval_tasks,
    extract_answer,
    extract_new_answer,
    gc,
    hf_token_input,
    lora_source_input,
    mo,
    normalize_mc_answer,
    pd,
    re,
    repeat_count,
    resolve_lora_spec,
    smart_med_template,
    snapshot_download,
    time,
    torch,
):
    if paired_eval_input.value and not lora_source_input.value.strip():
        raise ValueError("Paired evaluation requires an SFT adapter")

    def _evaluate_variant(_adapter_spec, _cohort, _routing):
        _repeats = max(1, int(repeat_count.value))
        _total_items = sum(len(v) for v in eval_tasks.values()) * _repeats
        mo.stop(_total_items == 0, mo.md("⚠️ No valid test samples found to evaluate."))

        _token = hf_token_input.value.strip()
        _model_dir = REPO_DIR / "models" / "Qwen3-VL-4B-Instruct"
        if not (_model_dir / "config.json").exists():
            with mo.status.spinner(title=f"Downloading base model {BASE_MODEL_ID}..."):
                snapshot_download(
                    repo_id=BASE_MODEL_ID,
                    local_dir=str(_model_dir),
                    token=_token or None,
                )

        _lora_cache = REPO_DIR / "models" / "lora_cache"
        _lora_path = resolve_lora_spec(_adapter_spec, _lora_cache, _token)
        _use_routing = _routing

        with mo.status.spinner(
            title=f"Loading {BASE_MODEL_ID}" + (f" + LoRA ({_lora_path})" if _lora_path else " (zero-shot)")
        ):
            _agent = MultiModalAgent(str(_model_dir), lora=_lora_path)

        _agent.agent.eval()
        if hasattr(_agent.processor, "tokenizer"):
            _agent.processor.tokenizer.padding_side = "left"
            if _agent.processor.tokenizer.pad_token_id is None:
                _agent.processor.tokenizer.pad_token_id = _agent.processor.tokenizer.eos_token_id
        if hasattr(_agent.processor, "image_processor") and hasattr(
            _agent.processor.image_processor, "max_pixels"
        ):
            _cur_max = getattr(_agent.processor.image_processor, "max_pixels", None)
            if not _cur_max or _cur_max > 1024 * 1024:
                _agent.processor.image_processor.max_pixels = 1024 * 1024

        _generation_limits = []

        def _try_batch_vlm(vlm_items, max_new_tokens=1024, max_image_side=None):
            _device = next(_agent.agent.parameters()).device
            _pil_images = []
            _inputs = None
            _generated_ids = None
            _trimmed = None
            try:
                _messages_batch = []
                for _item in vlm_items:
                    _img = Image.open(_item["image_path"]).convert("RGB")
                    if max_image_side and max(_img.size) > max_image_side:
                        _img.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
                    _pil_images.append(_img)
                    _messages_batch.append(
                        [
                            {"role": "system", "content": [{"type": "text", "text": _item["system_prompt"]}]},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": _img},
                                    {"type": "text", "text": _item["user_text"]},
                                ],
                            },
                        ]
                    )
                _inputs = _agent.processor.apply_chat_template(
                    _messages_batch,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding=True,
                )
                _inputs = {k: v.to(_device) if hasattr(v, "to") else v for k, v in _inputs.items()}
                with torch.inference_mode():
                    _generated_ids = _agent.agent.generate(**_inputs, max_new_tokens=max_new_tokens, do_sample=False)
                _trimmed = [
                    _out[len(_inp) :] for _inp, _out in zip(_inputs["input_ids"], _generated_ids)
                ]
                _generation_limits.extend([len(_ids) >= max_new_tokens and int(_ids[-1]) != _agent.processor.tokenizer.eos_token_id for _ids in _trimmed])
                return _agent.processor.batch_decode(
                    _trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
            except torch.cuda.OutOfMemoryError:
                return None
            finally:
                del _inputs, _generated_ids, _trimmed
                for _im in _pil_images:
                    _im.close()

        def _run_batch_vlm(vlm_items, max_new_tokens=1024):
            _pending = [(vlm_items, None)]
            _outputs = []
            while _pending:
                _items, _max_side = _pending.pop(0)
                _res = _try_batch_vlm(_items, max_new_tokens=max_new_tokens, max_image_side=_max_side)
                if _res is not None:
                    _outputs.extend(_res)
                    continue
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if len(_items) > 1:
                    _mid = len(_items) // 2
                    _pending.insert(0, (_items[_mid:], _max_side))
                    _pending.insert(0, (_items[:_mid], _max_side))
                elif _max_side is None:
                    _pending.insert(0, (_items, 768))
                else:
                    raise torch.cuda.OutOfMemoryError(
                        f"CUDA OOM even at batch_size=1 and max_image_side={_max_side}"
                    )
            return _outputs

        def _run_batched_chunks(vlm_items, max_new_tokens=1024, progress_bar=None, subtitle_prefix=""):
            _all_resps = []
            for _start in range(0, len(vlm_items), _batch_size):
                _chunk = vlm_items[_start : _start + _batch_size]
                _all_resps.extend(_run_batch_vlm(_chunk, max_new_tokens=max_new_tokens))
                if progress_bar is not None:
                    progress_bar.update(
                        increment=len(_chunk),
                        subtitle=f"{subtitle_prefix} ({min(_start + len(_chunk), len(vlm_items))}/{len(vlm_items)})",
                    )
            return _all_resps

        _out_dir = REPO_DIR / "outputs" / "predictions" / "sft_eval" / "paired"
        _out_dir.mkdir(parents=True, exist_ok=True)
        _batch_size = max(1, int(batch_size_input.value))
        _tag = _cohort

        (_out_dir / f"{_cohort}_sample_manifest.json").write_text(json.dumps({
            "cohort": _cohort, "seed": 42, "do_sample": False,
            "adapter": _lora_path, "routing": _routing,
            "samples": {f"{_ds}/{_task}": [{k: v for k, v in row.items() if k != "image_path"} for row in rows]
                        for (_ds, _task), rows in eval_tasks.items()},
        }, indent=2))
        raw_parquet_map = {}
        _rows_by_task = {}
        _uncertain_queue = []
        _cert_parse_failures = {}

        with mo.status.progress_bar(
            total=_total_items,
            title=f"Stage 1A/2: Initial Assessment (Batched) — {_tag} ({'routed' if _routing else 'direct'})",
            subtitle="Starting...",
            completion_title="Initial Assessment Complete",
            show_eta=True,
            show_rate=True,
        ) as _bar:
            for (_ds_name, _task), _samples in eval_tasks.items():
                if not _samples:
                    continue
                _slug = f"{_tag}_{_ds_name.lower().replace('-', '_')}_{_task.lower()}"
                _pq_path = _out_dir / f"{_slug}.parquet"
                _rows = []

                for _r in range(_repeats):
                    for _start in range(0, len(_samples), _batch_size):
                        _chunk = _samples[_start : _start + _batch_size]
                        _vlm_items = [
                            {
                                "image_path": _s["image_path"],
                                "system_prompt": SYSTEM_PROMPT,
                                "user_text": smart_med_template(_s["question"], _s["answer_type"]) if _routing else answer_prompt(_s["question"], _s["answer_type"]),
                            }
                            for _s in _chunk
                        ]
                        _t0 = time.time()
                        _generation_limits.clear()
                        _init_resps = _run_batch_vlm(_vlm_items, max_new_tokens=1024)
                        _batch_dt = time.time() - _t0
                        _per_sample_init_dt = _batch_dt / max(1, len(_chunk))

                        for _s, _init_resp, _hit_limit in zip(_chunk, _init_resps, _generation_limits):
                            _init_ans, _cert = parse_assessment(_init_resp)
                            _cert_norm = str(_cert).strip().upper()
                            _certainty_valid = _cert_norm in ("CERTAIN", "UNCERTAIN")
                            if _routing and not _certainty_valid:
                                _cert_parse_failures[(_ds_name, _task)] = _cert_parse_failures.get((_ds_name, _task), 0) + 1
                                _cert_norm = "UNCERTAIN"

                            _gt = _s["ground_truth_label"]
                            if _task == "MC":
                                _init_norm = normalize_mc_answer(_init_ans, _s["answer_type"])
                            else:
                                _init_norm = str(_init_ans).strip().upper()
                            _init_correct = int(_init_norm == _gt)

                            _row_idx = len(_rows)
                            _rows.append(
                                {
                                    "cohort": _cohort,
                                    "sample_id": _s["sample_id"],
                                    "image_sha256": _s["image_sha256"],
                                    "answer_parse_valid": _init_ans != "N/A",
                                    "certainty_parse_valid": _certainty_valid,
                                    "generation_limit": 1024,
                                    "hit_generation_limit": _hit_limit,
                                    "repeat": _r,
                                    "index": _s["index"],
                                    "dataset": _ds_name,
                                    "task": _task,
                                    "answer_type": _s["answer_type"],
                                    "lora_path": _lora_path or "zero-shot",
                                    "eval_mode": ("routed" if _routing else "direct"),
                                    "question": _s["question"],
                                    "ground_truth_label": _gt,
                                    "ground_truth_raw": _s["ground_truth_raw"],
                                    "initial_answer": _init_norm,
                                    "certainty": _cert_norm,
                                    "routed_to_collaboration": 0,
                                    "recruited_specialists": "",
                                    "model_calls": 1,
                                    "final_answer": _init_norm,
                                    "initial_correct": _init_correct,
                                    "exact_match": _init_correct,
                                    "latency_sec": round(_per_sample_init_dt, 3),
                                    "initial_response": _init_resp,
                                    "final_response": _init_resp,
                                }
                            )
                            if _use_routing and _cert_norm == "UNCERTAIN":
                                _uncertain_queue.append(
                                    {
                                        "task_key": (_ds_name, _task),
                                        "row_idx": _row_idx,
                                        "sample": _s,
                                        "init_resp": _init_resp,
                                        "init_time": _per_sample_init_dt,
                                    }
                                )

                        _bar.update(
                            increment=len(_chunk),
                            subtitle=f"{_ds_name} [{_task}] r{_r + 1}/{_repeats} ({_start + len(_chunk)}/{len(_samples)})",
                        )

                pd.DataFrame(_rows).to_parquet(_pq_path, index=False, engine="pyarrow")
                raw_parquet_map[(_ds_name, _task)] = _pq_path
                _rows_by_task[(_ds_name, _task)] = _rows

        if _use_routing and _uncertain_queue:
            _n_unc = len(_uncertain_queue)
            _router_sys = (
                "You are a medical resource allocation router. "
                "Your task is to allocate the medical question to the most appropriate specialist agents efficiently and effectively."
            )
            _mod_sys = (
                "You are a medical assistant who excels at summarizing and synthesizing "
                "based on multiple experts from various domain experts."
            )

            # Pass 2.1: Batched Router
            _t_router0 = time.time()
            _router_items = [
                {
                    "image_path": _u["sample"]["image_path"],
                    "system_prompt": _router_sys,
                    "user_text": apply_router_template(_u["sample"]["question"]),
                }
                for _u in _uncertain_queue
            ]
            with mo.status.progress_bar(
                total=_n_unc,
                title=f"Stage 1B/2: Batched Router for {_n_unc} UNCERTAIN samples",
                subtitle="Allocating specialists...",
                completion_title="Router Complete",
                show_eta=True,
                show_rate=True,
            ) as _rbar:
                _router_resps = _run_batched_chunks(
                    _router_items, max_new_tokens=1024, progress_bar=_rbar, subtitle_prefix="Router"
                )
            _router_per_sample = (time.time() - _t_router0) / max(1, _n_unc)

            # Build flattened Specialist requests
            _spec_items = []
            _spec_meta = []
            _specs_per_entry = []
            for _u_idx, (_u, _r_resp) in enumerate(zip(_uncertain_queue, _router_resps)):
                _parsed_specs = [
                    sp.strip()
                    for sp in re.findall(r"<specialist>(.*?)</specialist>", _r_resp, re.DOTALL)
                    if sp.strip()
                ][:MAX_SPECIALISTS]
                if not _parsed_specs:
                    _parsed_specs = ["Medical Imaging Expert"]
                _specs_per_entry.append(_parsed_specs)
                for _sp in _parsed_specs:
                    _role_desc = "Analyze the given medical image"
                    _spec_items.append(
                        {
                            "image_path": _u["sample"]["image_path"],
                            "system_prompt": f"Your role is {_sp}.\nYour task: {_role_desc}.\n Please analyze the given image to answer the question.",
                            "user_text": apply_specialist_template(
                                _u["sample"]["question"], answer_type=_u["sample"]["answer_type"]
                            ),
                        }
                    )
                    _spec_meta.append((_u_idx, _sp, _role_desc))

            # Pass 2.2: Batched Specialists
            _t_spec0 = time.time()
            with mo.status.progress_bar(
                total=len(_spec_items),
                title=f"Stage 1B/2: Batched Specialists ({len(_spec_items)} calls for {_n_unc} samples)",
                subtitle="Running specialists...",
                completion_title="Specialists Complete",
                show_eta=True,
                show_rate=True,
            ) as _sbar:
                _spec_resps = _run_batched_chunks(
                    _spec_items, max_new_tokens=1024, progress_bar=_sbar, subtitle_prefix="Specialists"
                )
            _spec_per_call = (time.time() - _t_spec0) / max(1, len(_spec_items))

            _reports_by_entry = [[] for _ in range(_n_unc)]
            for (_u_idx, _sp, _role_desc), _sp_resp in zip(_spec_meta, _spec_resps):
                _cnt = len(_reports_by_entry[_u_idx]) + 1
                _reports_by_entry[_u_idx].append(f"{_cnt}. {_sp} ({_role_desc}): {_sp_resp}".strip())

            # Pass 2.3: Batched Moderator
            _t_mod0 = time.time()
            _mod_items = [
                {
                    "image_path": _u["sample"]["image_path"],
                    "system_prompt": _mod_sys,
                    "user_text": apply_moderator_template(
                        _u["sample"]["question"],
                        report="\n\n".join(_reports_by_entry[_u_idx]),
                        answer_type=_u["sample"]["answer_type"],
                        initial_assessment=_u["init_resp"],
                    ),
                }
                for _u_idx, _u in enumerate(_uncertain_queue)
            ]
            with mo.status.progress_bar(
                total=_n_unc,
                title=f"Stage 1B/2: Batched Moderator for {_n_unc} UNCERTAIN samples",
                subtitle="Synthesizing final answers...",
                completion_title="Moderator Complete",
                show_eta=True,
                show_rate=True,
            ) as _mbar:
                _mod_resps = _run_batched_chunks(
                    _mod_items, max_new_tokens=1024, progress_bar=_mbar, subtitle_prefix="Moderator"
                )
            _mod_per_sample = (time.time() - _t_mod0) / max(1, _n_unc)

            # Update rows & re-save affected Parquet files
            _dirty_tasks = set()
            for _u_idx, (_u, _mod_resp) in enumerate(zip(_uncertain_queue, _mod_resps)):
                _s = _u["sample"]
                _task_key = _u["task_key"]
                _ds_name, _task = _task_key
                _specs = _specs_per_entry[_u_idx]
                _final_ans = extract_answer(_mod_resp, _s["answer_type"])
                _gt = _s["ground_truth_label"]
                if _task == "MC":
                    _final_norm = normalize_mc_answer(_final_ans, _s["answer_type"])
                else:
                    _final_norm = str(_final_ans).strip().upper()
                _final_correct = int(_final_norm == _gt)

                _row = _rows_by_task[_task_key][_u["row_idx"]]
                _row["routed_to_collaboration"] = 1
                _row["recruited_specialists"] = ", ".join(_specs)
                _row["model_calls"] = 1 + 1 + len(_specs) + 1
                _row["final_answer"] = _final_norm
                _row["exact_match"] = _final_correct
                # Latency for routed rows aggregates the per-sample init time with
                # global per-call averages for router/specialists/moderator (batched
                # generation makes true per-sample timing unavailable); treat as an estimate.
                _row["latency_sec"] = round(
                    _u["init_time"] + _router_per_sample + len(_specs) * _spec_per_call + _mod_per_sample,
                    3,
                )
                _row["final_response"] = _mod_resp
                _dirty_tasks.add(_task_key)

            for _task_key in _dirty_tasks:
                pd.DataFrame(_rows_by_task[_task_key]).to_parquet(
                    raw_parquet_map[_task_key], index=False, engine="pyarrow"
                )

        # Free VLM GPU memory; judging happens later in the judge notebook
        del _agent
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _fail_lines = [
            f"- `{ds}` (`{task}`): {cnt} rows had an unparseable `<certainty>` tag and were defaulted to UNCERTAIN (collab rate may be inflated)"
            for (ds, task), cnt in sorted(_cert_parse_failures.items())
            if cnt
        ]
        mo.md(
            "✅ **Answer Generation Completed & GPU Freed**\n"
            + "\n".join(f"- `{ds}` (`{task}`): `{path}`" for (ds, task), path in raw_parquet_map.items())
            + ("\n⚠️ Certainty parse failures (defaulted to UNCERTAIN):\n" + "\n".join(_fail_lines) if _fail_lines else "")
            + "\n➡️ **Next step:** push the predictions below, then run `judging_molab.py` "
            "to judge Free-Form answers and compare against the paper baselines."
        )
        return (raw_parquet_map,)

    _variants = (
        [("", "base_direct", False), (lora_source_input.value, "sft_direct", False),
         ("", "base_routed", True), (lora_source_input.value, "sft_routed", True)]
        if paired_eval_input.value else
        [(lora_source_input.value, "sft_paper" if lora_source_input.value.strip() else "zeroshot_pre_grpo", "Selective Routing" in eval_mode_input.value)]
    )
    raw_parquet_map = {}
    for _spec, _cohort, _routing in _variants:
        _variant_map, = _evaluate_variant(_spec, _cohort, _routing)
        raw_parquet_map.update({(f"{ds} [{_cohort}]", task): path for (ds, task), path in _variant_map.items()})
    return (raw_parquet_map,)


@app.cell
def _(
    HfApi,
    REPO_DIR,
    eval_hf_repo_input,
    hf_token_input,
    mo,
    push_eval_to_hf,
    raw_parquet_map,
):
    mo.stop(not raw_parquet_map, mo.md("No prediction files available for download."))

    _eval_dir = REPO_DIR / "outputs" / "predictions" / "sft_eval" / "paired"

    _hf_status_md = ""
    _target_repo = eval_hf_repo_input.value.strip()
    _tok = hf_token_input.value.strip()
    if push_eval_to_hf.value and _target_repo:
        if not _tok:
            _hf_status_md = "⚠️ Skipped Hugging Face upload: `HF_TOKEN` is empty."
        else:
            try:
                with mo.status.spinner(title=f"Uploading raw predictions to HF dataset `{_target_repo}`..."):
                    _api = HfApi(token=_tok)
                    _api.create_repo(
                        repo_id=_target_repo,
                        repo_type="dataset",
                        private=False,
                        exist_ok=True,
                    )
                    _api.upload_folder(
                        folder_path=str(_eval_dir),
                        repo_id=_target_repo,
                        repo_type="dataset",
                        commit_message="Overwrite paired base/SFT predictions with fixed samples and greedy decoding",
                        allow_patterns=[path.name for path in raw_parquet_map.values()] +
                            [f"{name.split('[')[-1].rstrip(']')}_sample_manifest.json" for name, task in raw_parquet_map],
                        delete_patterns=["*_judged*.parquet", "sft_eval_*.csv", "paired_*.csv", "sft_paper_*.parquet", "zeroshot_pre_grpo_*.parquet"],
                    )
                _hf_status_md = (
                    f"✅ Uploaded raw predictions to public HF dataset: "
                    f"[`{_target_repo}`](https://huggingface.co/datasets/{_target_repo})\n"
                    f"➡️ Run `judging_molab.py` next to judge Free-Form answers "
                    f"and produce the paper-baseline comparison tables."
                )
            except Exception as _exc:
                _hf_status_md = f"⚠️ Failed to upload to `{_target_repo}`: `{_exc}`"

    _buttons = []
    for (_ds, _task), _path in raw_parquet_map.items():
        if _path.exists():
            _buttons.append(
                mo.download(
                    data=_path.read_bytes(),
                    filename=_path.name,
                    mimetype="application/octet-stream",
                    label=f"⬇️ Download {_ds} [{_task}] Predictions Parquet",
                )
            )

    mo.vstack(
        [
            mo.md(f"### Export Raw Predictions (`{len(raw_parquet_map)}` benchmark tasks)"),
            *([mo.md(_hf_status_md)] if _hf_status_md else []),
            mo.hstack(_buttons, wrap=True),
        ]
    )
    return


if __name__ == "__main__":
    app.run()

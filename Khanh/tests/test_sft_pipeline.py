import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import ast
import contextlib
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sft_protocol import parse_assessment
from sft_reports import evaluation_reports

spec = importlib.util.spec_from_file_location("prepare_mixed_sft", ROOT / "scripts" / "prepare_mixed_sft.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class SFTPipelineTests(unittest.TestCase):
    def test_answer_survives_missing_certainty(self):
        self.assertEqual(parse_assessment("<ANSWER>left kidney</ANSWER>"), ("left kidney", "UNKNOWN"))
        self.assertEqual(parse_assessment("<certainty>CERTAIN</certainty>"), ("N/A", "CERTAIN"))

    def test_image_groups_and_test_exclusion(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dataset in ("Slake", "VQA-RAD", "PathQA"):
                for split in ("train", "test"):
                    rows = []
                    for index in range(8 if split == "train" else 1):
                        # Image zero deliberately overlaps benchmark test and train.
                        color = (index * 20, 10, 30)
                        if dataset == "Slake":
                            name = f"{split}_{index}/source.jpg"
                            image = root / dataset / "raw_data" / "imgs" / name
                            record = dict(img_name=name, question=f"Q{index}", answer="kidney" if index % 2 else "yes", base_type="vqa")
                        elif dataset == "VQA-RAD":
                            name = f"{split}_{index}.jpg"
                            image = root / dataset / "images" / name
                            record = dict(image_name=name, question=f"Q{index}", answer="kidney" if index % 2 else "yes")
                        else:
                            name = f"{split}_{index}"
                            image = root / dataset / "raw_data" / "images" / split / f"{name}.jpg"
                            record = dict(img_id=name, sent=f"Q{index}", label={"kidney" if index % 2 else "yes": 1})
                        image.parent.mkdir(parents=True, exist_ok=True)
                        Image.new("RGB", (8, 8), color).save(image)
                        rows.append(record)
                    (root / dataset / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            manifest = builder.build_dataset(root, root / "prepared", max_per_stratum=0, val_ratio=.3)
            train = builder.read_jsonl(root / "prepared" / "train.jsonl")
            val = builder.read_jsonl(root / "prepared" / "validation.jsonl")
            self.assertFalse({r["image_sha256"] for r in train} & {r["image_sha256"] for r in val})
            self.assertEqual(sum(manifest["excluded_test_image_rows"].values()), 3)
            self.assertEqual({r["task"] for r in train + val}, {"MC", "FF"})
            self.assertTrue(all(r["source_split"] == "train" for r in train + val))
            for row in train + val:
                self.assertTrue((root / "prepared" / row["images"][0]).is_file())

    def test_matched_comparison_uses_measured_scores(self):
        import pandas as pd

        common = dict(dataset="Slake", task="MC", index=1, sample_id="same", repeat=0,
                      question="Q", ground_truth_raw="YES", final_answer="YES", certainty="UNKNOWN",
                      initial_correct=1, routed_to_collaboration=0)
        frames = [pd.DataFrame([common | dict(cohort="base_direct", exact_match=0)]),
                  pd.DataFrame([common | dict(cohort="sft_direct", exact_match=1)])]
        result = evaluation_reports(frames)
        self.assertEqual(result["paired"].iloc[0]["SFT minus base (points)"], 100)
        self.assertNotIn("judge_correct", result["human_review_blinded"].columns)
        frames[1].loc[0, "sample_id"] = "different"
        with self.assertRaisesRegex(ValueError, "Incomplete paired coverage"):
            evaluation_reports(frames)

    def test_notebook_writes_four_matched_cohorts_and_routes(self):
        """Exercise notebook orchestration with inference replaced by a tiny deterministic fake."""
        import gc
        import re
        import time
        import pandas as pd
        from sft_protocol import answer_prompt

        tree = ast.parse((ROOT / "notebooks/sft/eval_sft_paper_molab.py").read_text())
        cell = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and any(a.arg == "paired_eval_input" for a in n.args.args)
                    and any(isinstance(n2, ast.FunctionDef) and n2.name == "_evaluate_variant" for n2 in n.body))
        cell.decorator_list = []
        fake_body = ast.parse('''
_generation_limits.extend([False] * len(vlm_items))
return ["<certainty>UNCERTAIN</certainty><answer>" + ("YES" if _adapter_spec else "NO") + "</answer>" for item in vlm_items]
''').body
        for node in ast.walk(cell):
            if isinstance(node, ast.FunctionDef) and node.name == "_try_batch_vlm":
                node.body = fake_body
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cell], type_ignores=[])), "inference-test", "exec"), namespace)

        class Status:
            def spinner(self, **kwargs):
                return contextlib.nullcontext()

            def progress_bar(self, **kwargs):
                return contextlib.nullcontext(SimpleNamespace(update=lambda **kw: None))

        def stop(condition, message):
            if condition:
                raise AssertionError(message)

        def agent(*args, **kwargs):
            return SimpleNamespace(agent=SimpleNamespace(eval=lambda: None),
                                   processor=SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0)))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models/Qwen3-VL-4B-Instruct").mkdir(parents=True)
            (root / "models/Qwen3-VL-4B-Instruct/config.json").write_text("{}")
            sample = dict(index=1, dataset="Slake", task="MC", answer_type="YES/NO", image_path="unused.jpg",
                          question="Q", ground_truth_label="YES", ground_truth_raw="YES", sample_id="same", image_sha256="image")
            values = dict(json=json, parse_assessment=parse_assessment, answer_prompt=answer_prompt,
                          paired_eval_input=SimpleNamespace(value=True), BASE_MODEL_ID="base", Image=None,
                          MAX_SPECIALISTS=3, MultiAgentAggregation=None, MultiModalAgent=agent, REPO_DIR=root,
                          SYSTEM_PROMPT="system", batch_size_input=SimpleNamespace(value=2),
                          eval_mode_input=SimpleNamespace(value="direct"), eval_tasks={("Slake", "MC"): [sample]},
                          extract_answer=lambda text, atype: parse_assessment(text)[0], extract_new_answer=None,
                          gc=gc, hf_token_input=SimpleNamespace(value=""), lora_source_input=SimpleNamespace(value="sft"),
                          mo=SimpleNamespace(status=Status(), stop=stop, md=lambda x: x), normalize_mc_answer=lambda x, t: x,
                          pd=pd, re=re, repeat_count=SimpleNamespace(value=1), resolve_lora_spec=lambda spec, *args: spec or None,
                          smart_med_template=lambda *args: "routed", snapshot_download=None, time=time,
                          torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
            for name in ("apply_moderator_template", "apply_router_template", "apply_specialist_template"):
                values[name] = lambda *args, **kwargs: "template"
            paths, = namespace["_"](**values)
            self.assertEqual(len(paths), 4)
            frames = [pd.read_parquet(path) for path in paths.values()]
            self.assertTrue(all(frame.loc[0, "sample_id"] == "same" for frame in frames))
            routed = pd.concat(frames).set_index("cohort")
            self.assertEqual(routed.loc["sft_routed", "model_calls"], 4)
            self.assertEqual(routed.loc["sft_direct", "model_calls"], 1)
            self.assertEqual(routed.loc["base_direct", "exact_match"], 0)
            self.assertEqual(routed.loc["sft_direct", "exact_match"], 1)


if __name__ == "__main__":
    unittest.main()

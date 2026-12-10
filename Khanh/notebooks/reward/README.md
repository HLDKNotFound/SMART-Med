# SMART-Med reward judge on Molab

Open `finetune_molab.py` in a **Molab CUDA GPU runtime**, review the form, and select **Start reward model fine-tuning**. The file is a standalone Marimo notebook with PEP 723 dependencies, following `notebooks/sft_v2/training_molab.py`. It can also run with `python finetune_molab.py` in an environment containing those dependencies; script mode uses the defaults and does not upload.

The notebook downloads `JayceonHo/MedVR-3K/judge.jsonl` and its images, validates message roles, score targets and image files, then trains `Qwen/Qwen3-VL-2B-Instruct`. Inputs contain the image, question and candidate response. The supervised assistant output is `<answer>logic|factual|image</answer>`, with each score from 1 to 5. This is generative SFT with assistant-token cross entropy, not chosen/rejected pairwise reward training. Existing dataset annotations are used directly; no external inference API is called.

## Reproduction settings

The [local paper](../../docs/SMART-Med.pdf), Appendix A (PDF page 14), explicitly specifies the **2B judge trained on MedVR-3K response-quality pairs for 10 epochs**, then frozen during GRPO. Other judge hyperparameters below follow [`scripts/sft_judge.sh`](../../scripts/sft_judge.sh); that script currently defaults to **5 epochs**. The notebook uses **10** to follow the paper.

| Setting | Default | Source |
| --- | --- | --- |
| Base model | Qwen3-VL-2B-Instruct | Paper Appendix A |
| Epochs | 10 | Paper Appendix A |
| LoRA | rank 16, alpha 32, all-linear | Repository judge script |
| Frozen modules | Vision encoder and aligner | Repository judge script |
| Learning rate / warmup | `1e-4` / `0.05` | Repository judge script |
| Precision / attention | bfloat16 / SDPA | Repository judge script |
| Maximum sequence length | 4096 | Repository judge script |
| Validation | Seeded random 10% of rows | Script split ratio; explicit seeded split here |
| Evaluation / checkpoint interval | Every 20 optimizer steps | Repository judge script |
| Train / eval batch | 2 / 1 on one GPU | Molab memory adaptation |
| Gradient accumulation | 24; nominal effective batch 48 | Adapts script batch `2 × 6 × 4 GPUs` |
| Checkpoint selection | Final checkpoint after all requested epochs | Explicit reproduction choice |

The paper used 8 H100 GPUs for its experiments. One Molab GPU and the declared software versions do not guarantee identical results. Select `float16` on GPUs without bfloat16 support, such as T4, and use batch 1 / accumulation 48 if needed. SDPA avoids a Flash Attention build dependency. The judge is shuffled normally; the answering model's difficulty curriculum is not copied into this judge workflow.

Validation is **row-based**, and images can appear in both splits. The manifest reports this overlap. Validation loss does not establish reward-ranking quality. The inherited `truncation_strategy=delete` can omit sequences exceeding 4096 tokens; inspect `training.log` for the encoded dataset counts. No benchmark results or GRPO results are implied by completing this notebook.

## Paths, credentials and artifacts

The notebook finds the enclosing SMART-Med project when present and otherwise works next to the standalone notebook. Set the working-directory field or `SMART_MED_REWARD_WORK_DIR` to a writable persistent location. Data follows `dataset/MedVR-3K/`. Each execution creates a fresh `output/reward/<run-id>/` containing:

- `prepared/`: deterministic training and validation files.
- `dataset_manifest.json`: resolved dataset commit, source/split hashes, label counts and image overlap.
- `smart_med_training_config.json`: actual settings, base-model commit, package versions and training command.
- `training.log`, `status.json` and `checkpoints/`: live logs and resumable training checkpoints.
- `preflight.log`: fresh-process imports of Transformers' Trainer, Qwen3-VL and ms-swift before downloading data/model.
- `failure_excerpt.txt` on a training failure: the first traceback, error messages and final output, preserving the underlying error when a launcher adds a long failure summary.
- `adapter/`: portable inference adapter, processor files when saved by ms-swift, metrics and manifests. Optimizer state and `args.json` are excluded from this export.

Mutable revisions default to `main`, but the notebook resolves each to an exact commit **before** downloading. Reuse the recorded commits via the revision fields or `SMART_MED_MEDVR_REVISION` and `SMART_MED_JUDGE_REVISION`. Split hashes use relative source records, independent of the runtime's absolute paths. Package versions are recorded for each run; the training framework is fixed to `ms-swift==4.6.2`, as in the reference SFT notebook. Its CLI uses assistant-only loss through [`loss_scale=default`](https://github.com/modelscope/ms-swift/blob/v4.6.2/swift/arguments/base_args/template_args.py).

`HF_TOKEN` and `HF_UN` are read from environment variables or a nearby `.env`, or entered in the form. Tokens are passed through the child environment rather than CLI arguments. **Upload is disabled by default**; enable it and choose a destination to publish the adapter after training. New repositories default to private; the visibility switch applies when creating a repository and does not change an existing repository's visibility. Existing files in a destination repository are not removed.

## Recovering from Hugging Face HTTP 429

The notebook disables the Xet transfer client with `HF_HUB_DISABLE_XET=1` before importing Hugging Face. It downloads `judge.jsonl` first, then downloads only the unique images referenced by that file, sequentially. Completed downloads at the same dataset commit are reused through Hugging Face's local file metadata; partially downloaded snapshot directories can be reused as well. The base model downloads with one worker.

Hub metadata calls and downloads retry HTTP 429 and transient server errors up to five times. They honor `Retry-After` or the `RateLimit` reset timer when present; without a reset header, a 429 waits 310 seconds for the five-minute quota window. Progress is displayed during the wait. See Hugging Face's [rate-limit documentation](https://huggingface.co/docs/hub/rate-limits) and [Xet environment setting](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhubdisablexet).

If an older notebook failed near the end of a download, keep `dataset/MedVR-3K/` and its `.cache/huggingface/` directory, update this notebook, rerun the setup cell, and submit the form again with the **same working directory**. Enter a valid `HF_TOKEN` if available. The downloader will reuse completed files rather than start over. Xet is also disabled in the already-imported HF configuration so rerunning setup applies the fix without deleting the cache.

## Diagnosing a training failure

Molab can include TensorFlow and Keras 3, which Transformers 4.x may discover when importing `Trainer`. This can cause `ModuleNotFoundError: tf_keras` followed by a Keras 3 compatibility error before training begins. The notebook explicitly sets `USE_TORCH=1`, `USE_TF=0`, `USE_FLAX=0` and `FORCE_TF_AVAILABLE=0` before library imports and in every training/preflight child environment. This selects the [PyTorch backend in Transformers](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/utils/import_utils.py). It does not require installing `tf-keras` or changing Molab's shared TensorFlow packages.

After updating an already-open notebook, rerun setup and submit the form again with the same working directory. Preflight and training run in fresh Python processes, so the backend switches apply even if the parent kernel previously imported Transformers. Import failures now appear in `preflight.log` before model/dataset downloads. Actual GPU training remains a separate check.

The notebook runs `sys.executable -m swift.cli.sft` in one process with the notebook's Python environment. Distributed launcher variables are removed from the child environment. In ms-swift 4.6.2, even `NPROC_PER_NODE=1` makes the [`swift` launcher](https://github.com/modelscope/ms-swift/blob/v4.6.2/swift/cli/main.py) use `torchrun`; its final `ChildFailedError` can obscure the earlier exception. That wrapper message alone does not identify an underlying dependency, data, or CUDA error.

The **Previous training log** accordion reads the most recent existing log in the default working directory without starting training. Open it after rerunning setup to inspect an older failure. For a custom working directory, inspect that run's `training.log` directly. New failures also save and display `failure_excerpt.txt`, including the first traceback and exception messages rather than just the last lines. Fixing the launcher and diagnostics does not establish that the underlying training error is resolved; the original exception is still needed if training fails again.

## Use the frozen judge for GRPO

Use the generated local adapter directory with the existing reward plugin:

```bash
export VLM_JUDGE_BASE_MODEL=Qwen/Qwen3-VL-2B-Instruct
export VLM_JUDGE_LORA=/path/to/output/reward/RUN_ID/adapter
```

[`medical_vqa_rewards.py`](../../scripts/plugin/medical_vqa_rewards.py) merges the adapter, freezes all judge parameters and extracts expected scores from logits over tokens `1..5`. It normalizes each score with `(score - 1) / 4`, then combines logic/factual/image dimensions with weights `0.3 / 0.5 / 0.2`. This notebook only trains the judge; GRPO remains a separate stage.

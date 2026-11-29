# EN4554 Deep Learning for Vision: Assignment 1

Manawadu D.N. (220380J), Nadha M.I. (220409J)

| Part | Topic | Notebook | Details |
|---|---|---|---|
| 1 | LoRA variant on a vision–language model: does **LoRA+** transfer to SmolVLM-256M? | [`part1/part1_loraplus_submission.ipynb`](part1/part1_loraplus_submission.ipynb) | [`part1/README.md`](part1/README.md) |
| 2 | LoRA fine-tuning a small LLM (Qwen2.5-0.5B-Instruct) for tool calling | [`part2/part2_ToolCalling_LoRA_submission.ipynb`](part2/part2_ToolCalling_LoRA_submission.ipynb) | – |

The assignment brief is in `EN4554_Assignment.pdf`. Both notebooks are saved **with their outputs**, so every number
in the report can be read directly from them without running anything.

## Reproducing the results

### Part 1: `part1/part1_loraplus_submission.ipynb`

The notebook rebuilds every table and figure in the Part 1 report from the saved results in `part1/outputs/`. Those
results were produced by `part1/part1_loraplus_smolvlm.py` on an RTX 4090; the notebook lists the exact command for
each experiment.

**Rebuild all tables and figures (no GPU, under a minute):**

1. Open the notebook in Colab (File → Open notebook → GitHub → paste this repository's URL → choose
   `part1/part1_loraplus_submission.ipynb`), or locally in Jupyter from inside `part1/`.
2. Runtime → Run all.

On a fresh Colab runtime the first cell clones this repository to get the code and the saved results. Locally it needs
`pandas` and `matplotlib`.

**Retrain from scratch (GPU):**

1. Runtime → Change runtime type → **T4 GPU**.
2. In the first code cell, set `RUN_TRAINING = True`.
3. Runtime → Run all.

Section 8 then installs the training packages and retrains tuned LoRA and tuned LoRA+ on VQAv2 (seed 42, full budget),
and prints their test accuracy next to the saved results. Each run takes about 10 min on an RTX 4090; on a T4 we
estimate 25–40 min per run (not measured). Expect about ±1 point of difference from GPU non-determinism.

To rerun every experiment (grid, 3-seed comparison, δ, connector and tower ablation on both datasets, about 9 GPU-hours
on an RTX 4090), see [`part1/README.md`](part1/README.md).

### Part 2: `part2/part2_ToolCalling_LoRA_submission.ipynb`

The notebook is self-contained: it builds the agent and the five tools, generates the train / val / test data, evaluates
the baseline and the engineered-prompt baseline, trains the LoRA adapter, evaluates it, and runs the failure analysis.

1. Open the notebook in Colab (File → Open notebook → GitHub → paste this repository's URL → choose
   `part2/part2_ToolCalling_LoRA_submission.ipynb`).
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → Run all. Allow Google Drive access when asked: the adapter, checkpoints and result tables are saved to
   `MyDrive/en4554_part2_colab_final_v1/`, so a disconnected session resumes where it stopped.

The first cell installs the pinned versions (`transformers==4.57.6`, `peft==0.17.1`, `accelerate==1.10.1`). If it prints
that `transformers` was already imported, use Runtime → Restart session and Run all again. LoRA training took 6.3 min on a
T4. All runs use seed 42.

Notes:
- If an adapter already exists in the run folder, training is skipped and the saved adapter is evaluated. Set
  `FORCE_RETRAIN = True`, or change `RUN_NAME`, in the second code cell to train again.
- To run without Google Drive, set `USE_DRIVE = False`; results are then saved under `./en4554_part2_colab_final_v1/`.
- The main table is saved as `results_table.csv` in the run folder.

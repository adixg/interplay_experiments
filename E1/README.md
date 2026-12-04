# E1: Which problems should RL train on?

Code for Experiment E1, a replication of Section 3 of Zhang, Neubig and Yue (2025), *On the Interplay of
Pre-Training, Mid-Training, and RL on Reasoning Language Models* (arXiv:2512.07783).

E1 evaluates the released base model (pre-trained on op 2-10), the four released RL models trained from it
(op 7-10, 9-12, 11-14 and 17-20) and our run of the paper's mid-training recipe on op 11-14 (Mid 11-14). Every model
is evaluated on the validation set (op 2-20, 200 problems per op) with 64 samples per problem and scored with
answer-only scoring and with the strict (process-verified) scorer, in the authors' released version and in our
corrected version.

## Contents

| File | Purpose |
|---|---|
| `scripts/prepare_midtrain_data.py` | Build the mid-training mix (20% op 2-10, 80% op 11-14, 1B tokens) from the authors' train split |
| `scripts/midtrain.py`, `jobs_midtrain.sbatch` | Mid-training (pack the data, then 1,907 steps of continued pre-training) |
| `scripts/eval_checkpoints.py`, `jobs_eval.sbatch` | Generate 64 samples per problem with vLLM; writes answer-only results |
| `scripts/build_gold_dependency_graphs.py` | Reference dependency graphs of the validation problems |
| `scripts/score_dependency_graphs.py` | Strict scoring of the samples (`--parser corrected` or `--parser released`) |
| `scripts/check_scorer_fix.py` | Validation of the corrected scorer |
| `scripts/analyze_e1.py` | All numbers of the E1 report, written to `results/e1/numbers.json` |
| `utils/solution_dependency_graph.py` | Solution parser, corrected version |
| `utils/solution_dependency_graph_original.py` | Solution parser, the authors' released version |
| `utils/text_preprocess.py`, `utils/packing.py` | Prompt format and sequence packing, copied from the authors' code |
| `utils/answer.py` | Answer extraction |

## Steps

Run from the root of this folder. The job scripts use the PACE environment in `~/scratch/DLTProject/pace_env.sh`.

1. **Models and data** (from https://huggingface.co/Interplay-LM-Reasoning):
   ```bash
   hf download Interplay-LM-Reasoning/extrapolation_rl --include "id2-10_0.2easy_0.3medium_0.5hard/base/*" \
     "id2-10_0.2easy_0.3medium_0.5hard/rl/*" --local-dir models/extrapolation_rl
   hf download Interplay-LM-Reasoning/composition --repo-type dataset --include "val/*" --local-dir data/composition
   ```
2. **Mid-training** (Mid 11-14):
   ```bash
   B=models/extrapolation_rl/id2-10_0.2easy_0.3medium_0.5hard/base
   python scripts/prepare_midtrain_data.py --model $B --out-dir data/midtrain
   python scripts/midtrain.py --model $B --data data/midtrain/mix11-14_s0.jsonl --output-dir models/midtrain/mt11-14 --pack-only
   sbatch -J mt11-14 --export=ALL,RUN=mt11-14,DATA=data/midtrain/mix11-14_s0.jsonl jobs_midtrain.sbatch
   ```
3. **Evaluation**: one job per model; the commands are at the top of `jobs_eval.sbatch`. Outputs go to
   `results/e1/base`, `results/e1/e1_rl/<range>` and `results/e1/mt11-14`.
4. **Strict scoring**, with both scorers:
   ```bash
   python scripts/build_gold_dependency_graphs.py data/composition/val results/e1/gold_graphs --parser corrected
   python scripts/build_gold_dependency_graphs.py data/composition/val results/e1/gold_graphs_original --parser released
   for m in base mt11-14 e1_rl/op7-10 e1_rl/op9-12 e1_rl/op11-14 e1_rl/op17-20; do
     case $m in e1_rl/*) s=e1_rl_strict/${m#e1_rl/}; o=e1_rl_strict_original/${m#e1_rl/};; *) s=${m}_strict; o=${m}_strict_original;; esac
     python scripts/score_dependency_graphs.py results/e1/gold_graphs results/e1/$m --results-dir results/e1/$s --parser corrected
     python scripts/score_dependency_graphs.py results/e1/gold_graphs_original results/e1/$m --results-dir results/e1/$o --parser released
   done
   ```
5. **Scorer validation and analysis**:
   ```bash
   python scripts/check_scorer_fix.py --model mt11-14
   python scripts/analyze_e1.py
   ```

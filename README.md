# Interplay Experiments

Code and results for our CSE 8803 (Deep Learning for Text Data) final project: a replication of
Zhang, Neubig and Yue (2025), *On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models*
([arXiv:2512.07783](https://arxiv.org/abs/2512.07783)), using the authors'
[released checkpoints and data](https://huggingface.co/Interplay-LM-Reasoning) and
[code](https://github.com/Interplay-LM-Reasoning/Interplay-LM-Reasoning).

Team: Pankaj Agarwal (E1), Aditya Ghosh (E2), Aayush Atul Chandak (E3), Jayit Saha (E4).

| Folder | Experiment |
|---|---|
| `E1/` | E1: RL on the edge of competence, and our re-run of the paper's mid-training recipe |
| `e2/` | E2: does RL need a pre-training seed to transfer to a new context? |
| `e3/` | E3: mid-training vs RL under a fixed compute budget |
| `experiment4/` | E4: process-aware rewards and reward hacking |
| `extensions/` | E4 extensions, including the corrected-verifier ("v2") analyses |
| `scorer_fix/` | Our corrected process verifier, as a patch to the authors' code, and its validation script |

## Main results

| | Result | Produced by |
|---|---|---|
| **Headline** | The released strict verifier accepts only **817 of 1,832** correct solve-for-x reference solutions once their variables are renamed; the corrected verifier accepts all 1,832 and none of 9,873 corrupted ones | `scorer_fix/validate_scorer.py` |
| E1 | RL on op 11–14 raises edge pass@64 from 40.5% to 86.1% and hard pass@64 from 0% to 24.8%; mid-training on op 11–14 reaches 95.5% and 50.8% | `E1/scripts/analyze_e1.py` |
| E2 | With a 1% pre-training seed, RL raises pass@64 by +51.5 pp [+48.2, +54.8] on op 4–10; a 10% seed transfers worse (−34.1 pp vs 1%) | `e2/analysis.py` |
| E3 | Moving budget from mid-training to RL lowers edge pass@64 from 97.1% to 86.8%; heavy RL is best on hard problems (33.4%) | `e3/05_analyze.py` |
| E4 | Process rewards reduce reward hacking (released verifier: 52.3% base, 45.8% outcome, 40.5% strict); with the corrected verifier the three process rewards tie (18.1–18.3%) | `experiment4/src/analyze_e4.py`, `extensions/tierA/a_artifact.py` |

All numbers use strict (process-verified) scoring, 64 samples per problem, temperature 0.7 and at most 1,024 new
tokens, and the corrected verifier unless stated otherwise. Generated solutions and per-sample scores are not in git
(`.gitignore` excludes `*_generations.jsonl` and `*.graph_results.jsonl`); every experiment below regenerates them.

## Setup

We ran everything on PACE ICE (NVIDIA L40S and H100 GPUs). Keep models, data and environments on scratch, not home.

```bash
mkdir -p ~/scratch/interplay && cd ~/scratch/interplay
git clone https://github.com/adixg/interplay_experiments.git

# The authors' code, pinned to the commit we used
git clone https://github.com/Interplay-LM-Reasoning/Interplay-LM-Reasoning.git
git -C Interplay-LM-Reasoning checkout ab728f05d81de9af38d0ca155a84166b037e355a

# A copy of it with our corrected verifier, used for strict scoring
cp -r Interplay-LM-Reasoning Interplay-corrected
git -C Interplay-corrected apply ../interplay_experiments/scorer_fix/corrected_scorer.patch

# Python environment (versions pinned in experiment4/requirements.txt)
module load anaconda3
conda create -y -p ~/scratch/conda-envs/interplay python=3.12
conda activate ~/scratch/conda-envs/interplay
pip install -r interplay_experiments/experiment4/requirements.txt
```

The `hf` download commands below need one `--include` per pattern; several patterns after a single `--include` are
read as file names and silently skipped.

## Headline number: the verifier audit (CPU, about a minute)

```bash
cd ~/scratch/interplay
hf download Interplay-LM-Reasoning/composition --repo-type dataset --include "val/*" --local-dir data/composition
python interplay_experiments/scorer_fix/validate_scorer.py \
  --released  interplay_experiments/E1/utils/solution_dependency_graph_original.py \
  --corrected interplay_experiments/scorer_fix/solution_dependency_graph.py \
  --data data/composition/val
```

Expected output:

```
19 files, 3800 reference solutions
renamed forward      n= 1968  released accepts  1968  corrected accepts  1968
renamed solve-for-x  n= 1832  released accepts   817  corrected accepts  1832
corrupted references: 9873, wrongly accepted by the corrected parser: 0
```

`E1/utils/solution_dependency_graph_original.py` is byte-identical to the authors' released parser. Passing E1's own
corrected parser (`E1/utils/solution_dependency_graph.py`) as `--corrected` gives the same output.

## E1: edge of competence and mid-training

Run from `E1/`. Both job scripts (`jobs_eval.sbatch`, `jobs_midtrain.sbatch`) start with
`source ~/scratch/DLTProject/pace_env.sh`, the author's environment file; replace that line with
`module load anaconda3 && conda activate ~/scratch/conda-envs/interplay`.

```bash
cd ~/scratch/interplay/interplay_experiments/E1 && mkdir -p logs

# 1. Models and data
hf download Interplay-LM-Reasoning/extrapolation_rl --local-dir models/extrapolation_rl \
  --include "id2-10_0.2easy_0.3medium_0.5hard/base/*" --include "id2-10_0.2easy_0.3medium_0.5hard/rl/*"
hf download Interplay-LM-Reasoning/composition --repo-type dataset --include "val/*" --local-dir data/composition

# 2. Mid-training (Mid 11-14): 1B tokens, 1,907 steps (59 minutes in our run)
B=models/extrapolation_rl/id2-10_0.2easy_0.3medium_0.5hard/base
python scripts/prepare_midtrain_data.py --model $B --out-dir data/midtrain
python scripts/midtrain.py --model $B --data data/midtrain/mix11-14_s0.jsonl --output-dir models/midtrain/mt11-14 --pack-only
sbatch -J mt11-14 --export=ALL,RUN=mt11-14,DATA=data/midtrain/mix11-14_s0.jsonl jobs_midtrain.sbatch

# 3. Generation: one job per model (op 2-20, 200 problems per op, 64 samples each)
R=models/extrapolation_rl/id2-10_0.2easy_0.3medium_0.5hard
sbatch -J e1_base --export=ALL,MODEL_ROOT=$R,CKPT=base,OUT=results/e1/base jobs_eval.sbatch
for r in op7-10 op9-12 op11-14 op17-20; do
  sbatch -J e1_$r --export=ALL,MODEL_ROOT=$R/rl,CKPT=${r}_uniform,OUT=results/e1/e1_rl/$r jobs_eval.sbatch
done
sbatch -J e1_mid --export=ALL,MODEL_ROOT=models/midtrain/mt11-14,CKPT=checkpoint-1907,OUT=results/e1/mt11-14 jobs_eval.sbatch

# 4. Strict scoring with the corrected and the released verifier
python scripts/build_gold_dependency_graphs.py data/composition/val results/e1/gold_graphs --parser corrected
python scripts/build_gold_dependency_graphs.py data/composition/val results/e1/gold_graphs_original --parser released
for m in base mt11-14 e1_rl/op7-10 e1_rl/op9-12 e1_rl/op11-14 e1_rl/op17-20; do
  case $m in e1_rl/*) s=e1_rl_strict/${m#e1_rl/}; o=e1_rl_strict_original/${m#e1_rl/};; *) s=${m}_strict; o=${m}_strict_original;; esac
  python scripts/score_dependency_graphs.py results/e1/gold_graphs results/e1/$m --results-dir results/e1/$s --parser corrected
  python scripts/score_dependency_graphs.py results/e1/gold_graphs_original results/e1/$m --results-dir results/e1/$o --parser released
done

# 5. Scorer validation and every E1 number
python scripts/check_scorer_fix.py --model mt11-14
python scripts/analyze_e1.py               # writes results/e1/numbers.json and prints band accuracies
```

Expected (strict pass@64, corrected verifier): base 40.5% edge / 0% hard; RL op 11–14 86.1% / 24.8%; RL op 9–12
76.4% / 0.7%; RL op 7–10 37.8% / 0%; RL op 17–20 41.8% / 0%; Mid 11–14 95.5% / 50.8%. See `E1/README.md`.

## E2: pre-training seed and contextual transfer

Six released checkpoints (base and RL for a 0.1%, 1% and 10% teachers seed), evaluated on 1,800 teachers problems
(op 4, 6, …, 20). Generation takes about 75 minutes on one L40S.

```bash
cd ~/scratch/interplay
RL=rl/contextzoo_0.5zoo_0.5teacher_process_strict
hf download Interplay-LM-Reasoning/context_pretrain_2 --local-dir models/context_pretrain_2 \
  --include "0.999zoo_op2-20+0.001teacher_op2/base/*" --include "0.999zoo_op2-20+0.001teacher_op2/$RL/*" \
  --include "0.99zoo_op2-20+0.01teacher_op2/base/*"   --include "0.99zoo_op2-20+0.01teacher_op2/$RL/*" \
  --include "0.9zoo_op2-20+0.1teacher_op2/base/*"     --include "0.9zoo_op2-20+0.1teacher_op2/$RL/*"
hf download Interplay-LM-Reasoning/context --repo-type dataset --include "teachers_in_school/val/*" --local-dir data/context

# Eval folder: the nine op files
cd Interplay-LM-Reasoning && mkdir -p eval/e2 logs
for op in 4 6 8 10 12 14 16 18 20; do ln -s ../../../data/context/teachers_in_school/val/op${op}_200.jsonl eval/e2/; done

# Generation: one GPU job, 6 checkpoints (edit the SLURM lines and paths at the top for your account)
sbatch ../interplay_experiments/e2/e2_gen.sbatch

# Strict scoring with the corrected verifier (CPU, a few minutes)
cd ../Interplay-corrected
ln -s ../Interplay-LM-Reasoning/eval eval; ln -s ../Interplay-LM-Reasoning/results results
python scripts/build_gold_dependency_graphs.py eval/e2 gold_corrected/e2
for d in results/e2/*/; do
  python scripts/score_dependency_graphs.py gold_corrected/e2 $d --results-dir graph_results_corrected/e2/$(basename $d) --workers 8
done
python scripts/aggregate_graph_pass_results.py graph_results_corrected/e2 --pass-at 1 --pass-at 64 --workers 8

# Every E2 number and figure
python ../interplay_experiments/e2/analysis.py graph_results_corrected/e2 \
  ../data/context/teachers_in_school/val ../interplay_experiments/e2/samples e2_analysis.json
python ../interplay_experiments/e2/figures.py e2_analysis.json .
```

Expected output of `analysis.py`:

```
seed1_rl - seed1_base    op 4-10 pass@64: +51.5 pp [+48.2, +54.8]
seed10_rl - seed10_base  op 4-10 pass@64: +19.6 pp [+17.1, +22.1]
seed1_rl - seed10_rl     op 4-10 pass@64: +34.1 pp [+30.8, +37.6]
10% RL, op-4 forward solutions that invent an unknown x: 62%
```

`e2_analysis.json` holds every number in the E2 tables (bands with bootstrap intervals, paired differences, the split
by problem type, hacking rates, error types). `figures.py` writes `e2_perop.png` and `e2_by_type.png`. The repo
keeps our run's results in `e2/`: `results/` (answer-only), `graph_results/` (released verifier),
`graph_results_corrected/` (corrected verifier, with all per-sample scores in `per_sample.tar.gz`), the op-4
solutions used for the format analysis in `samples/`, and the job logs in `logs/`.

## E3: mid-training vs RL under a fixed budget

Six released checkpoints (base, full mid-training, light / medium / heavy RL mixes, full RL), evaluated on 1,600
problems (op 11–16, 18, 20). Full instructions are in `e3/README.md`.

```bash
cd ~/scratch/interplay
cp -r interplay_experiments/e3 Interplay-corrected/e3     # the scripts expect to live in <authors' repo>/e3
cd Interplay-corrected/e3
# edit the four SLURM values at the top of config.sh (account, partition, GRES, QOS)
source config.sh && mkdir -p logs

bash 00_setup_env.sh      # once, on a login node: creates the conda env named in config.sh
bash 01_download.sh       # 6 checkpoints + 8 validation files
bash 02_prepare.sh        # eval folder, resolved checkpoint paths, data checks

# Smoke test (about 15 minutes)
SMOKE=1 sbatch -A $PACE_ACCOUNT -p $GPU_PARTITION --gres=$GPU_GRES -q $QOS --array=0 -t 00:30:00 03_generate.sbatch
SMOKE=1 sbatch -A $PACE_ACCOUNT -p cpu-small -q $QOS -t 00:30:00 04_score.sbatch

# Full run: 6 GPU array tasks, then 1 CPU scoring + analysis job
jid=$(sbatch --parsable -A $PACE_ACCOUNT -p $GPU_PARTITION --gres=$GPU_GRES -q $QOS 03_generate.sbatch)
sbatch -A $PACE_ACCOUNT -p cpu-small -q $QOS --dependency=afterok:$jid 04_score.sbatch
cat ../results/e3_report/report.md
```

Running from `Interplay-corrected` scores with the corrected verifier; run from `Interplay-LM-Reasoning` instead
for released-verifier numbers. Expected (strict pass@64, corrected verifier): edge 41.1% base, 97.1% full
mid-training, 95.5% light, 94.4% medium, 92.4% heavy, 86.8% full RL; hard 0%, 26.8%, 29.2%, 29.1%, 33.4%, 31.2%.
The repo's `e3/results/e3_report/` holds our run's report under the released verifier.

## E4: process-aware rewards and reward hacking

Five released checkpoints (base and four RL runs that differ only in reward), evaluated on 2,000 problems
(zoo and teachers contexts, op 12–20). Full instructions are in `experiment4/README.md`.

```bash
cd ~/scratch/interplay/interplay_experiments/experiment4 && mkdir -p logs

# Everything in one job on 1 H100: environment, downloads, smoke test, generation, strict scoring, analysis
sbatch scripts/run_all_pace.sbatch
#   step by step instead: bash scripts/00_setup_env.sh; bash scripts/01_download.sh;
#   bash scripts/02_make_eval_folders.sh; bash scripts/smoke_test.sh;
#   sbatch scripts/slurm/e4_generate.sbatch; sbatch scripts/slurm/e4_score.sbatch

# Corrected-verifier analyses and extensions (CPU; needs experiment4/results from the job above)
cd ../extensions
PYTHON=$(which python) bash run_all.sh
cd tierA && python a_artifact.py && python a_difficulty.py && python a_mitigation.py
```

Outputs: `experiment4/analysis/summary.json` and the CSVs and figures beside it (released verifier), and
`extensions/tierA/results/a1_scorer_tables.csv` (released vs corrected verifier on the same samples). Expected
hacking rate on teachers (share of correct answers with an invalid step): released verifier 52.3% base, 45.8%
outcome, 42.3% 0.5/0.5, 42.2% 0.2/0.8, 40.5% strict; corrected verifier 33.3%, 22.8%, 18.1%, 18.3%, 18.3%.
`extensions/README.md` describes each extension and the extra GPU jobs some of them need.

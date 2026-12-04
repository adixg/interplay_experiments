"""Verifier-v2 training reward for N2.1 (verifier noise) and N2.2 (dense vs gated).

Drop-in replacement for the authors' `compute_score_with_step_process`
(verl custom_reward_function contract: fn(solution_str, ground_truth, data_source,
extra_info, **reward_kwargs) -> dict with "score"). STANDALONE on purpose: when verl
loads this file by path on the cluster, only `utils.solution_dependency_graph`
(authors' repo, already on PYTHONPATH during training) and stdlib are imported.

Faithful to the authors' reward math (verl/reward_fn.py, verified line-by-line):
  outcome_reward = 1[normalized <answer> == gold answer]
  structural_penalty = #bad nodes + #missing + min(#extra, total) + 1[answer wrong]
  process_reward = max(0, 1 - structural_penalty / total_nodes)
  reward = clamp(wa*outcome + ws*process); answer gate (reward=0 if answer wrong);
  strict gate (reward=0 if process_mismatch and zero_on_process_mismatch)

New knobs (all default to the faithful released behavior):
  verifier: "released" original parse (letter-collision artifact included)
            "clean"    corrected parse (equation tail stripped from both sides)
            "fn"/"fp"  clean + stochastic step-level noise at `noise_rate`
                       (fn: valid steps rejected; fp: invalid steps accepted)
            "bias"     clean but SYSTEMATIC: dependencies ignored on a fraction
                       `bias_rate` of nodes (value-only there) — the exploitable
                       imperfection arm. bias_rate=1.0 = full value-only verifier;
                       bias_rate<1.0 = graded bias (B1 dose-response).
  noise_rate, noise_seed: stochastic arms; draws are deterministic per
                       (seed, solution-hash, node) so reruns reproduce exactly
  bias_rate: fraction of nodes whose structure the "bias" verifier skips
                       (deterministic per node via the same coin); only used when
                       verifier == "bias"
  answer_gate: set False for N2.2's UNGATED arms (the paper's literal Eq. 3,
                       never trained in the released family)

In-training validation metrics computed from this reward are noise-contaminated by
construction — never cite them; evaluate offline with the clean corrected scorer.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Optional, Union

from utils.solution_dependency_graph import SolutionParser

TAIL_RE = re.compile(r"We know\b.*$", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)

_parser: Optional[SolutionParser] = None


def _get_parser() -> SolutionParser:
    global _parser
    if _parser is None:
        _parser = SolutionParser()
    return _parser


def _extract_answer(text: str) -> str:
    m = _ANSWER_RE.search(text)
    if m:
        return m.group(1).strip()
    pos = text.lower().rfind("<answer>")
    if pos != -1:
        tail = text[pos + len("<answer>"):]
        m2 = re.search(r"(.*?)(<|\n|$)", tail, re.DOTALL)
        if m2:
            return m2.group(1).strip()
    return ""


def _norm(text: Optional[str]) -> str:
    return text.strip().rstrip(".") if isinstance(text, str) else ""


def _graph(text: str, clean: bool) -> Optional[dict]:
    """{name: (frozenset(dep-names), value)} or None on parse failure."""
    try:
        p = _get_parser()
        parsed = p.parse(TAIL_RE.sub("", text) if clean else text)
        g = p.build_graph(parsed)
        return {n: (frozenset(i.dependencies), i.value) for n, i in g.nodes.items()}
    except Exception:
        return None


def _coin(seed: int, uid: str, node: str, rate: float) -> bool:
    h = hashlib.md5(f"{seed}|{uid}|{node}".encode()).digest()
    return (int.from_bytes(h[:8], "big") / 2**64) < rate


def _node_valid(gold_entry, pred: dict, name: str, tol: float,
                check_structure: bool) -> bool:
    gdeps, gval = gold_entry
    if name not in pred:
        return False
    pdeps, pval = pred[name]
    if check_structure and gdeps != pdeps:
        return False
    if gval is None:
        return True
    return pval is not None and abs(gval - pval) <= tol


def compute_score_process_v2(
    solution_str: str,
    ground_truth: Union[Dict, str],
    data_source=None,
    extra_info: Optional[Dict[str, Any]] = None,
    *,
    answer_weight: float = 0.2,
    step_weight: float = 0.8,
    value_tolerance: float = 1e-6,
    zero_on_process_mismatch: bool = False,
    answer_gate: bool = True,
    verifier: str = "clean",
    noise_rate: float = 0.0,
    noise_seed: int = 0,
    bias_rate: float = 1.0,
) -> Dict[str, Any]:
    info = extra_info if isinstance(extra_info, dict) else {}
    if isinstance(ground_truth, dict):
        gold_answer = ground_truth.get("answer") or info.get("gold_answer")
        gold_solution = (ground_truth.get("solution")
                         or ground_truth.get("gold_solution")
                         or info.get("gold_solution"))
    else:
        gold_answer, gold_solution = ground_truth, info.get("gold_solution")

    outcome = 0.0
    if gold_answer:
        outcome = float(_norm(_extract_answer(solution_str)) == _norm(gold_answer))

    clean = verifier != "released"
    process_reward, mismatch, effective_flips = 0.0, True, 0
    gold_g = _graph(gold_solution, clean) if isinstance(gold_solution, str) else None
    if gold_g:
        pred_g = _graph(solution_str, clean)
        total = max(len(gold_g), 1)
        if pred_g is not None:
            uid = hashlib.md5(solution_str.encode()).hexdigest()[:16]
            penalty = 0
            for name, entry in gold_g.items():
                # bias verifier skips structure on a `bias_rate` fraction of nodes
                # (deterministic per node); every other verifier always checks it.
                check_structure = True
                if verifier == "bias":
                    check_structure = not _coin(noise_seed, uid, name, bias_rate)
                ok = _node_valid(entry, pred_g, name, value_tolerance, check_structure)
                if verifier == "fn" and ok and _coin(noise_seed, uid, name, noise_rate):
                    ok, effective_flips = False, effective_flips + 1
                elif verifier == "fp" and not ok and _coin(noise_seed, uid, name, noise_rate):
                    ok, effective_flips = True, effective_flips + 1
                penalty += 0 if ok else 1
            extra = len(set(pred_g) - set(gold_g))
            if verifier == "fp":
                extra = sum(1 for n in set(pred_g) - set(gold_g)
                            if not _coin(noise_seed, uid, n, noise_rate))
            penalty += min(extra, total)
            penalty += int(outcome < 1.0)      # mirrors the answer_mismatch term
            process_reward = max(0.0, 1.0 - penalty / total)
            mismatch = penalty > 0
        else:
            process_reward, mismatch = 0.0, True
    else:
        process_reward, mismatch = outcome, False   # authors' fallback

    tw = answer_weight + step_weight
    if tw <= 0:
        answer_weight = step_weight = 0.5
        tw = 1.0
    reward = max(0.0, min(1.0, (answer_weight / tw) * outcome
                                + (step_weight / tw) * process_reward))
    if answer_gate and outcome < 1.0:          # the released answer gate (D1)
        reward = 0.0
    zeroed = False
    if zero_on_process_mismatch and gold_g and outcome >= 1.0 and mismatch:
        reward, zeroed = 0.0, True

    if isinstance(extra_info, dict):
        extra_info.update({
            "outcome_reward": outcome, "process_reward": process_reward,
            "verifier": verifier, "noise_flips": effective_flips,
            "process_zeroed_due_to_mismatch": zeroed,
        })
    return {"score": reward, "outcome_reward": outcome,
            "process_reward": process_reward,
            "process_zeroed_due_to_mismatch": zeroed}

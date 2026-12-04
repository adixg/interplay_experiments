# N2.3 — Reward curricula (KILLED — design stub only)

Question: do annealed process-weight schedules (outcome-first→process-later, or the
reverse, or hacking-rate-adaptive) beat static mixes at matched compute?

Killed in the design review: 200 GRPO steps is too short for schedule effects to
separate from run noise, and each cell costs a full training run better spent on
N2.1/N2.2. If Tier-2 results show strong time-dependence of the process signal
(e.g., in N2.1's reward dynamics), revive with: arms = {anneal-up, anneal-down,
adaptive-on-measured-hacking, static-0.2/0.8}, 2 seeds, matched ∫(1−α)dt across
arms, implemented as a time-dependent `answer_weight` in common/reward_v2.py
(pass the global step via extra_info).

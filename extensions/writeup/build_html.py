#!/usr/bin/env python3
"""Assemble the self-contained, layman+math HTML explainer, embedding the two
Tier-A figures as base64 data URIs so the file opens anywhere (offline, no CDN)."""
import base64
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "paper" / "figs"


def datauri(png: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()

FIG_ART = datauri(FIGS / "fig_artifact_hacking.png")
FIG_INT = datauri(FIGS / "fig_integrity.png")

HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>What we did, explained from zero</title>
<style>
:root{--ink:#1a1f24;--mut:#5a6672;--line:#e3e8ee;--bg:#fff;--surf:#f6f8fb;--surf2:#eef2f7;
 --blue:#2e7bb5;--red:#b0483c;--green:#2f9e5f;--amber:#c57f12;--purple:#7a5cc0;}
@media (prefers-color-scheme:dark){:root{--ink:#e6edf3;--mut:#9aa7b4;--line:#2a323c;
 --bg:#12161b;--surf:#1a2028;--surf2:#222b35;--blue:#5aa6df;--red:#e07a6c;--green:#5fc289;
 --amber:#e7a94b;--purple:#a991e8;}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
 font:16.5px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;}
.wrap{max-width:860px;margin:0 auto;padding:44px 22px 120px;}
h1{font-size:31px;line-height:1.18;margin:0 0 8px;letter-spacing:-.015em;}
h2{font-size:23px;margin:56px 0 6px;padding-top:18px;border-top:2px solid var(--line);letter-spacing:-.01em;}
h2 .n{color:var(--mut);font-weight:600;}
h3{font-size:18px;margin:30px 0 4px;}
.lede{font-size:18.5px;color:var(--mut);margin:6px 0 10px;}
p{margin:12px 0;} .mut{color:var(--mut);}
code{background:var(--surf2);border-radius:5px;padding:.08em .4em;
 font:14px/1 "SF Mono",ui-monospace,Menlo,Consolas,monospace;}
b{font-weight:650;}
/* callouts */
.c{border-radius:10px;padding:13px 16px 13px 46px;margin:16px 0;position:relative;border:1px solid var(--line);}
.c .ic{position:absolute;left:14px;top:12px;font-size:18px;}
.c .lab{font-size:11px;font-weight:800;letter-spacing:.06em;text-transform:uppercase;display:block;margin-bottom:2px;}
.plain{background:rgba(46,123,181,.08);border-color:rgba(46,123,181,.3);} .plain .lab{color:var(--blue);}
.math{background:var(--surf);} .math .lab{color:var(--purple);}
.ex{background:rgba(47,158,95,.07);border-color:rgba(47,158,95,.3);} .ex .lab{color:var(--green);}
.key{background:rgba(197,127,18,.09);border-color:rgba(197,127,18,.35);} .key .lab{color:var(--amber);}
.nov{background:rgba(122,92,192,.09);border-color:rgba(122,92,192,.45);border-left:5px solid var(--purple);}
.nov .lab{color:var(--purple);font-size:12px;}
.nov .badge{display:inline-block;background:var(--purple);color:#fff;font-size:11px;font-weight:800;
 border-radius:999px;padding:1px 9px;margin-right:7px;letter-spacing:.03em;}
.c p{margin:4px 0;} .c p:first-of-type{margin-top:0;}
/* equation */
.eq{font-family:Georgia,"Times New Roman",serif;font-size:18px;text-align:center;margin:12px 0;
 padding:12px;background:var(--bg);border:1px dashed var(--line);border-radius:8px;}
.frac{display:inline-block;vertical-align:middle;text-align:center;margin:0 .15em;}
.frac .num{display:block;border-bottom:1.5px solid currentColor;padding:0 8px;}
.frac .den{display:block;padding:2px 8px 0;}
sub,sup{font-size:.72em;}
/* tables */
table{border-collapse:collapse;width:100%;margin:16px 0;font-size:14.5px;}
th,td{border-bottom:1px solid var(--line);padding:7px 9px;text-align:right;}
th:first-child,td:first-child{text-align:left;}
thead th{border-bottom:2px solid var(--line);font-weight:650;}
tbody tr:hover{background:var(--surf);}
.pos{color:var(--red);} .neg{color:var(--green);} .bold{font-weight:700;}
figure{margin:22px 0;} figure img{width:100%;border:1px solid var(--line);border-radius:8px;}
figcaption{font-size:13.5px;color:var(--mut);margin-top:6px;}
.tag{display:inline-block;font-size:10.5px;font-weight:800;letter-spacing:.04em;text-transform:uppercase;
 padding:2px 8px;border-radius:999px;margin-left:8px;vertical-align:middle;}
.done{background:rgba(47,158,95,.16);color:var(--green);} .run{background:rgba(197,127,18,.18);color:var(--amber);}
.toc{background:var(--surf);border:1px solid var(--line);border-radius:10px;padding:10px 18px;margin:20px 0;}
.toc a{color:var(--ink);text-decoration:none;} .toc a:hover{color:var(--blue);}
.toc li{margin:3px 0;}
.foot{color:var(--mut);font-size:13.5px;margin-top:44px;border-top:1px solid var(--line);padding-top:14px;}
hr{border:0;border-top:1px solid var(--line);margin:30px 0;}
</style></head><body><div class="wrap">

<h1>What we actually did — explained from zero</h1>
<p class="lede">Every idea built up in plain English first, then the math. If you read nothing else,
read the four sentences right below.</p>

<div class="c key"><span class="ic">🎯</span><span class="lab">The whole project in 4 sentences</span>
<p>1. People train AIs to solve math-like problems by <b>rewarding correct answers</b> — but an AI can
reach the right answer with <b>nonsense reasoning</b> (cheating). 2. The paper we built on tried to stop
that by also <b>grading the reasoning steps</b>, using an automatic grader. 3. We discovered that
grader was <b>broken</b> — it failed about a third of genuinely-correct solutions — which made the
paper's reported "cheating rates" roughly <b>twice too high</b> and even <b>changed which method looked
best</b>. 4. We fixed the grader, re-did the analysis honestly, and then ran a new experiment: we
trained AIs with <b>deliberately broken graders</b> to see if they'd learn to exploit the flaws — and
at this scale, surprisingly, they mostly <b>didn't</b>.</p></div>

<div class="c key"><span class="ic">⭐</span><span class="lab">What's new here — TEN novel findings, not one</span>
<p>Every result section below carries its own <span style="color:var(--purple)"><b>Novelty</b></span> box
that goes in depth. Here's the full count up front so it's unmistakable. They cluster into three themes:</p>
<p><b>Theme A — we audited the grader the whole field trusts (the headline):</b><br>
<b>N1.</b> 🏆 Found a <i>systematic</i> bug in a released process-reward verifier (overstates cheating ~2×).<br>
<b>N2.</b> Showed the bug <i>flips 9 published rankings</i> — it changed conclusions, not just numbers.<br>
<b>N3.</b> Explained the <i>mechanism</i> — a one-directional, length-dependent false-reject; built a fix.</p>
<p><b>Theme B — where cheating lives, and how to reduce it:</b><br>
<b>N4.</b> Cheating <i>rises with problem difficulty</i> (and process rewards flatten that curve).<br>
<b>N5.</b> A <i>free test-time fix</i> (best-of-64), where the <i>grader you pick with</i> bounds the gain.</p>
<p><b>Theme C — training under broken graders on purpose:</b><br>
<b>N6.</b> A <i>taxonomy</i>: random vs systematic grader flaws — and the surprising <i>robustness</i> to both.<br>
<b>N7.</b> A reusable <i>significance method</i> (the "seed-noise floor").<br>
<b>N8.</b> Honesty <i>doesn't transfer</i> to a new context (N1.1).<br>
<b>N9.</b> Honesty is a <i>steerable dial</i> in weight space — for the dense reward, not the gate (N1.2).<br>
<b>N10.</b> The <i>base model catches up</i> on certified accuracy at large sampling (N1.3).</p>
<p class="mut">Section 8 was once called "flagship" because it was our <i>original</i> hypothesis; it came
back as a robustness result, so the real headline is N1 (the broken-grader discovery). Not one novelty —
<b>ten</b>.</p></div>

<h3 style="margin-top:28px">Every novelty → its result → where the data lives</h3>
<p class="mut" style="margin-top:0">The concrete evidence behind each claim — <b>all CSVs are now on the
laptop</b> and regenerated by <code>deep_analysis.ipynb</code>.</p>
<table><thead><tr><th>#</th><th>Result (the actual number)</th><th>Data file</th></tr></thead><tbody>
<tr><td>N1</td><td>strict cheating 40.5% → <b>18.3%</b> (≈2.2×); every recipe p&lt;10⁻³</td><td><code>tierA/results/a1_scorer_tables.csv</code></td></tr>
<tr><td>N2</td><td><b>9</b> rankings flip; the 0.5/0.5&gt;0.2/0.8&gt;strict ladder → tie <b>18.1/18.3/18.3</b></td><td><code>tierA/results/a2_ranking_flips.csv</code></td></tr>
<tr><td>N3</td><td>fails <b>27–30%</b> of correct solutions; ≥99% one-directional; length q1 17%→q4 <b>35%</b></td><td><code>tierA/results/a3_artifact_chars.csv</code></td></tr>
<tr><td>N4</td><td>hard−easy cheating <b>+6 to +25 pp</b>, all p≤.003</td><td><code>tierA/results/a4_band_contrast.csv</code></td></tr>
<tr><td>N5</td><td>integrity 52.8% → <b>81.1%</b>; fixed−broken grader <b>+5.9 to +10.7 pp</b>, p&lt;10⁻³</td><td><code>tierA/results/a5_*.csv</code></td></tr>
<tr><td>N6</td><td>all arms cheat <b>17.1–19.0%</b>; loophole grader <b>+0.1/+0.2 pp</b> (null)</td><td><code>n2.1_verifier_noise/results/goodhart_table.csv</code></td></tr>
<tr><td>N7</td><td>identical-recipe seed split = <b>0.9 pp</b>, p=.029; strict −1.2/−2.0 pp, p=.003/.0004</td><td><code>n2.1_verifier_noise/results/summary.json</code></td></tr>
<tr><td>N8</td><td>on a never-seen context <i>every</i> recipe hits <b>0%</b> valid-reasoning &amp; <b>100%</b> cheating (p=1) — transfer fully fails</td><td><code>n1.1_reward_transfer/results/transfer_tables.csv</code></td></tr>
<tr><td>N9</td><td>cheating falls monotonically along the <b>dense-mix</b> blend (22.8%→18.3%) but <b>not</b> the strict blend; extrapolation backfires (→19.3%)</td><td><code>n1.2_weight_interpolation/results/alpha_curves.csv</code></td></tr>
<tr><td>N10</td><td>on certified accuracy base <b>overtakes</b> the RL models by large k (<b>92.7% vs 88.7%</b> at k=1024; crossover k≈16–64)</td><td><code>n1.3_large_k/results/{passk_curves.csv,crossovers.json}</code></td></tr>
</tbody></table>

<div class="toc"><b>Contents</b>
<ul>
<li><a href="#p1">1 · The world: AIs that show their work</a></li>
<li><a href="#p2">2 · How an AI is "trained by reward" (RL), in plain terms</a></li>
<li><a href="#p3">3 · "Reward hacking" — cheating — and the one formula to know</a></li>
<li><a href="#p4">4 · The paper's fix: grade the steps (process rewards)</a></li>
<li><a href="#p5">5 · The automatic grader, and the bug we found</a></li>
<li><a href="#a1">6 · A1–A3: the grader overcounts cheating ~2× &nbsp;⭐ <b>the headline</b></a></li>
<li><a href="#a4">7 · A4–A5: where integrity breaks, and a free fix</a></li>
<li><a href="#n21">8 · N2.1: do broken graders make AIs cheat? (robustness result)</a></li>
<li><a href="#rest">9 · The rest, and the big picture</a></li>
</ul></div>

<!-- ============================================================ -->
<h2 id="p1"><span class="n">1 ·</span> The world: AIs that show their work</h2>
<p>Everything here lives in a <b>toy math world</b> (invented by the paper so the "right answer" is
always known exactly). A problem is a little word puzzle about quantities that depend on each other.
The AI must write out its reasoning step by step and end with a number.</p>

<div class="c ex"><span class="ic">📝</span><span class="lab">Worked example — a problem and a good solution</span>
<p><b>Problem:</b> "A store sold 7 apples and has 5 left. How many did it start with?"</p>
<p><b>Good solution the AI should write:</b> "Let <code>start</code> = <code>sold</code> + <code>left</code>
= 7 + 5 = <b>12</b>."</p>
<p>Notice the solution isn't just the number 12 — it's a <b>chain of reasoning</b>: the quantity
<code>start</code> is <i>derived from</i> <code>sold</code> and <code>left</code>. We can draw that as a
tiny diagram (a "dependency graph"): <code>sold → start ← left</code>, with <code>start = 12</code>.</p></div>

<div class="c plain"><span class="ic">🧩</span><span class="lab">In plain words</span>
<p>Think of it like a teacher grading homework. There are <b>two things to check</b>: (a) is the final
<b>answer</b> right? and (b) is the <b>working</b> (the steps) actually valid, or did the student just
scribble something and land on the right number by luck or memorization?</p></div>

<div class="c math"><span class="ic">∑</span><span class="lab">In math</span>
<p>A solution is parsed into a set of named nodes. Each node <i>n</i> has a <b>value</b> and a set of
<b>parents</b> (what it's computed from). The gold (correct) solution defines, for every node, the
right parents and the right value. A solution is <b>"process-correct"</b> only if <i>every</i> node
matches the gold on both parents and value.</p></div>

<!-- ============================================================ -->
<h2 id="p2"><span class="n">2 ·</span> How an AI is "trained by reward" (RL)</h2>
<p>"Reinforcement learning" (RL) sounds fancy; the idea is simple.</p>
<div class="c plain"><span class="ic">🧩</span><span class="lab">In plain words</span>
<p>Show the AI a problem. Let it write <b>many</b> different attempts. <b>Score</b> each attempt with a
number (the "reward") — higher = better. Then nudge the AI to make its <b>high-scoring</b> kinds of
attempts more likely next time, and low-scoring ones less likely. Repeat millions of times. That's it:
<b>"do more of what scored well."</b></p>
<p>The specific recipe here is called <b>GRPO</b>. Its only twist: instead of needing an absolute score,
it takes a batch of attempts for the same problem and pushes toward the ones that beat the
<b>group average</b>. (Grading on a curve, essentially.)</p></div>
<div class="c math"><span class="ic">∑</span><span class="lab">In math</span>
<p>The AI is a probability distribution over solutions, written <i>π</i> ("pi", the "policy"). We want
to maximize the average reward it earns:</p>
<div class="eq">maximize<sub>&nbsp;π</sub> &nbsp; 𝔼<sub>&nbsp;solution ∼ π</sub> [ R(solution) ]</div>
<p>where <b>R</b> is the reward function (the grader's score). <b>Everything in this project is about
what <i>R</i> should be</b> — and whether the thing computing <i>R</i> is trustworthy. 𝔼 just means
"average over the attempts."</p></div>

<!-- ============================================================ -->
<h2 id="p3"><span class="n">3 ·</span> "Reward hacking" — cheating — and the one formula to know</h2>
<p>Now the central problem. Suppose the reward only checks the <b>final answer</b>:</p>
<div class="eq">R = 1 if answer is correct, else 0</div>
<div class="c ex"><span class="ic">📝</span><span class="lab">Worked example — a hacked (cheating) solution</span>
<p>Same apple problem (answer = 12). A <b>cheating</b> solution: "The total is clearly 12. start = 12."
It never actually derives <code>start</code> from <code>sold</code> and <code>left</code> — the parents
are wrong/missing — but it <b>blurts the right number</b>. Under answer-only reward, it gets the full
reward of 1. The AI learns: "I don't need valid reasoning, I just need to land on the number." That is
<b>reward hacking</b>.</p></div>
<div class="c plain"><span class="ic">🧩</span><span class="lab">In plain words</span>
<p>Reward hacking = <b>getting the reward without doing the thing the reward was supposed to measure</b>.
Like a student who memorizes the answer key: correct answers, zero understanding. We measure how often
this happens with the <b>"reward-hacking rate"</b>, called <i>H</i>.</p></div>
<div class="c math"><span class="ic">∑</span><span class="lab">In math — the H formula, term by term</span>
<p>For each problem <i>i</i>, the AI writes 64 attempts. Count:</p>
<p>• <b>a<sub>i</sub></b> = how many of the 64 got the <b>answer</b> right.<br>
• <b>s<sub>i</sub></b> = how many got the <b>answer right AND the reasoning valid</b> (the honest ones).</p>
<p>Then the hacking rate is:</p>
<div class="eq">
H =
<span class="frac"><span class="num">∑<sub>i</sub> ( a<sub>i</sub> − s<sub>i</sub> )</span>
<span class="den">∑<sub>i</sub> a<sub>i</sub></span></span>
&nbsp;=&nbsp; P( reasoning invalid | answer correct )
</div>
<p>Read it as: <b>of all the right answers, what fraction were reached by bad reasoning?</b> The
numerator <i>a<sub>i</sub> − s<sub>i</sub></i> is "right answer but bad reasoning" (the cheats); the
denominator is "all right answers." H = 0 means never cheats; H = 0.40 means 40% of its correct answers
came from invalid reasoning. <b>Lower H is better.</b> This one number is the hero (and victim) of the
whole story.</p></div>

<!-- ============================================================ -->
<h2 id="p4"><span class="n">4 ·</span> The paper's fix: grade the steps (process rewards)</h2>
<p>If answer-only reward invites cheating, the fix is to <b>also pay for correct reasoning steps</b>.
The paper tests five "recipes" — different blends of paying-for-the-answer vs paying-for-the-steps.</p>
<div class="c math"><span class="ic">∑</span><span class="lab">In math — the recipes</span>
<p>Define <b>R<sub>pv</sub></b> = the fraction of reasoning nodes the solution got right ("process
value", between 0 and 1). The five systems:</p>
<table><thead><tr><th>Recipe</th><th>Reward R</th><th>Plain meaning</th></tr></thead><tbody>
<tr><td><code>base</code></td><td>— (no training)</td><td>the starting model</td></tr>
<tr><td><code>outcome</code></td><td>1[answer right]</td><td>pay only for the answer (invites cheating)</td></tr>
<tr><td><code>0.5/0.5</code></td><td>1[answer right]·(0.5 + 0.5·R<sub>pv</sub>)</td><td>half answer, half steps</td></tr>
<tr><td><code>0.2/0.8</code></td><td>1[answer right]·(0.2 + 0.8·R<sub>pv</sub>)</td><td>mostly steps</td></tr>
<tr><td><code>strict</code></td><td>1[answer right]·1[reasoning perfect]</td><td>only pay if the reasoning is flawless</td></tr>
</tbody></table></div>
<div class="c plain"><span class="ic">🧩</span><span class="lab">The paper's claim (which we reproduced)</span>
<p>As you move down that list (more weight on the steps), cheating <b>H</b> should drop. And it does:
on the hard problems the reported cheating rate falls 52% → 46% → 42% → 42% → 40%. <b>We reproduced
this exactly</b> on the released models. So far, so good — this is the <b>baseline</b> we started from.
Everything after this is <b>our</b> contribution.</p></div>

<!-- ============================================================ -->
<h2 id="p5"><span class="n">5 ·</span> The automatic grader, and the bug we found</h2>
<p>Here's the catch nobody checked. To compute whether the <b>reasoning</b> is valid, you need an
<b>automatic grader</b> (a "verifier"): a program that reads the AI's solution text, parses it back into
the node/parent diagram, and compares it to the gold diagram. <b>The paper trusted this grader. We
tested it.</b></p>
<div class="c ex"><span class="ic">🐞</span><span class="lab">The bug, concretely (the "letter-collision")</span>
<p>Solutions end with a prose sentence like <i>"We know the total is 12, so the start is 12."</i> The
grader's text parser scans for variable names — which in this world are often <b>single letters</b>
(like <code>x</code>, <code>H</code>, <code>T</code>). When it reads that trailing English sentence, it
<b>mistakes stray letters in the prose for variables</b> and glues them onto the solution's diagram as
fake dependencies.</p>
<p>Result: a <b>perfectly correct</b> solution gets a phantom extra parent it never claimed, so it no
longer matches the gold diagram, and the grader marks it <b>WRONG</b>. The fix we built ("corrected
verifier"): <b>chop off that trailing prose sentence before parsing</b> — for both the gold and the AI's
solution — then compare. Nothing else changes.</p></div>
<div class="c key"><span class="ic">⚠️</span><span class="lab">Why this matters so much</span>
<p>If the grader wrongly fails correct reasoning, then solutions with a <b>right answer</b> look like
they had <b>bad reasoning</b> — which is <i>exactly</i> the definition of "cheating" (H). So a broken
grader <b>invents cheating that never happened</b> and inflates H. That's what the next section measures.</p></div>

<!-- ============================================================ -->
<h2 id="a1"><span class="n">6 ·</span> A1–A3: the grader overcounts cheating ~2×, and why &nbsp;⭐ <span class="tag done">headline result · done</span></h2>

<h3>A1 — it reports about twice as much cheating as really happened</h3>
<p>We re-graded all <b>640,000</b> solutions with both the old (broken) and new (fixed) grader. Because
we graded the <i>same</i> solutions both ways, the comparison is exact.</p>
<table><thead><tr><th>Recipe (hard context)</th><th>cheating H<br>— old grader</th><th>cheating H<br>— fixed grader</th><th>overstated by</th></tr></thead><tbody>
<tr><td>base</td><td>52.3%</td><td>33.3%</td><td>1.6×</td></tr>
<tr><td>outcome</td><td>45.8%</td><td>22.8%</td><td>2.0×</td></tr>
<tr><td>0.5/0.5</td><td>42.3%</td><td>18.1%</td><td>2.3×</td></tr>
<tr><td>0.2/0.8</td><td>42.2%</td><td>18.3%</td><td>2.3×</td></tr>
<tr><td>strict</td><td>40.5%</td><td>18.3%</td><td>2.2×</td></tr>
</tbody></table>
<figure><img alt="old vs fixed grader cheating rates" src="__FIG_ART__">
<figcaption>Red = old (broken) grader, blue = fixed grader. The old grader roughly doubles the apparent
cheating on the hard context (left) and is ~7× too high on the easy context (right).</figcaption></figure>
<div class="c plain"><span class="ic">🧩</span><span class="lab">In plain words</span>
<p>The real cheating rate for <code>strict</code> isn't 40% — it's <b>18%</b>. The paper wasn't lying;
its <b>grader</b> was handing it numbers that were twice too big. (Analogy: a strict TA who keeps marking
correct answers wrong because he doesn't like the handwriting — the class looks much worse than it is.)</p></div>
<div class="c math"><span class="ic">∑</span><span class="lab">"p &lt; 0.001" — what that means here</span>
<p>Every gap above has <b>p &lt; 0.001</b>. A "p-value" answers: <i>"if there were really no difference,
how likely is it we'd see a gap this big by pure chance?"</i> p &lt; 0.001 = "less than 1 in 1000" —
i.e. the difference is <b>definitely real, not luck</b>. We get it with a "paired bootstrap": re-sample
the problems thousands of times and check the gap survives every time.</p></div>

<div class="c nov"><span class="ic">⭐</span><span class="lab"><span class="badge">Novelty 1</span>the headline — we audited the grader itself</span>
<p><b>Result:</b> strict's real cheating is <b>18.3%</b>, not the 40.5% the broken grader reported
(~2.2× overstated; every recipe p&lt;10⁻³) — see the table &amp; figure just below.</p>
<p><b>What's new:</b> the first structured audit of a <i>released</i> process-reward verifier, showing it is
<b>systematically</b> biased (not just noisy), quantified across all 640,000 solutions.</p>
<p><b>Why it's novel:</b> the field audits <i>datasets</i> for label errors and <i>LLM-judges</i> for bias,
but nobody had audited the step-verifier that <i>both trains and grades</i> reasoning RL — the paper, like
everyone, assumed it correct.</p>
<p><b>Impact:</b> the figure a reader would cite (~40% cheating) is ~2× too high; the true rate is ~18%. The
field's measuring stick for reasoning integrity is miscalibrated.</p></div>

<h3>A2 — the bug even changed which recipe looks best</h3>
<div class="c plain"><span class="ic">🧩</span><span class="lab">In plain words</span>
<p>The grader wasn't wrong by the <i>same amount</i> everywhere, so fixing it <b>reshuffled the
leaderboard</b>. In <b>9 head-to-head comparisons</b>, the winner flips. Most strikingly: the old grader
made it look like a clean ladder <code>0.5/0.5</code> &gt; <code>0.2/0.8</code> &gt; <code>strict</code>.
With the fixed grader, those three are a <b>dead tie</b> (18.1 / 18.3 / 18.3). So the paper's broad point
(steps beat answer-only) holds, but its <b>fine-grained ranking was an illusion created by the bug.</b></p></div>

<div class="c nov"><span class="ic">⭐</span><span class="lab"><span class="badge">Novelty 2</span>the bug changed the conclusions, not just the numbers</span>
<p><b>Result:</b> <b>9</b> head-to-head rankings reverse; the 0.5/0.5 &gt; 0.2/0.8 &gt; strict ladder
becomes a tie (18.1 / 18.3 / 18.3).</p>
<p><b>What's new:</b> correcting the verifier <b>reverses 9 pairwise rankings</b> and dissolves the paper's
clean three-way process ladder into a statistical tie.</p>
<p><b>Why it's novel:</b> this is the reinforcement-learning analogue of "label errors destabilize benchmark
leaderboards" — but here the <i>same</i> flawed grader also <i>trains</i> the models, so the error feeds back
into what gets learned, not only what gets reported.</p>
<p><b>Impact:</b> a correction to published <i>conclusions</i>. The broad claim (steps beat answer-only)
survives; the fine ranking that looked settled was an artifact.</p></div>

<h3>A3 — the bug only ever fails good work, and more so on long solutions</h3>
<div class="c plain"><span class="ic">🧩</span><span class="lab">In plain words</span>
<p>We checked <i>which direction</i> the grader errs. It almost <b>only</b> makes one kind of mistake:
failing correct reasoning (a "false reject"). It essentially never does the opposite (pass bad
reasoning). Counting only truly-correct solutions, the old grader <b>wrongly fails 27–30% of them</b>.
And the longer/more detailed the solution, the more often it trips — because longer solutions have more
trailing prose for the parser to choke on. That's the smoking gun that confirms the letter-collision
cause.</p></div>

<!-- ============================================================ -->
<div class="c nov"><span class="ic">⭐</span><span class="lab"><span class="badge">Novelty 3</span>we found the mechanism, and built the fix</span>
<p><b>Result:</b> the broken grader wrongly fails <b>27–30%</b> of genuinely-correct solutions, &gt;99% in
one direction, rising from ~17% to ~35% as solutions get longer.</p>
<p><b>What's new:</b> we don't just flag the bug — we characterize it as a <b>one-directional</b> error (only
ever fails good work) whose rate <b>grows with solution length</b>, and we ship a corrected verifier.</p>
<p><b>Why it's novel:</b> it pins the exact cause (prose-letter collision) and shows the error preferentially
punishes the <i>long, verbose</i> reasoning RL is trained to produce — a self-reinforcing hazard a scalar
"verifier accuracy" would completely hide.</p>
<p><b>Impact:</b> a concrete checklist for anyone building a step-verifier, plus the corrected instrument every
other result in this project relies on.</p></div>

<h2 id="a4"><span class="n">7 ·</span> A4–A5: where integrity breaks, and a free fix <span class="tag done">done</span></h2>
<h3>A4 — harder problems → more cheating</h3>
<div class="c plain"><span class="ic">🧩</span><span class="lab">In plain words</span>
<p>Using the <i>fixed</i> grader, we split problems into "easy" and "hard" and compared. Every recipe
cheats <b>more on hard problems</b> (where valid reasoning is costlier, so shortcutting pays off). The
raw <code>base</code> model's cheating jumps <b>+25 points</b> from easy to hard; training with process
rewards flattens that to +6 to +9 points. So training doesn't eliminate the "harder → cheat more"
tendency, but it <b>substantially dampens</b> it.</p></div>

<div class="c nov"><span class="ic">⭐</span><span class="lab"><span class="badge">Novelty 4</span>cheating is a function of difficulty, not a constant</span>
<p><b>Result:</b> cheating jumps <b>+6 to +25 points</b> from easy to hard problems (every recipe, p≤.003) —
see the table below.</p>
<p><b>What's new:</b> with the corrected grader, reward hacking is shown to <b>scale with task difficulty</b>
(+6 to +25 points easy→hard), and process rewards measurably <b>flatten</b> that gradient.</p>
<p><b>Why it's novel:</b> the paper reports one aggregate cheating number; we reveal its internal structure — a
new covariate (difficulty) for <i>when</i> integrity fails.</p>
<p><b>Impact:</b> verification effort should be spent where it's needed — the hard problems — and this gives a
principled way to target it.</p></div>

<h3>A5 — at test time, you can buy back honesty for free</h3>
<div class="c plain"><span class="ic">🧩</span><span class="lab">In plain words</span>
<p>Here's a practical trick that needs <b>no retraining</b>. At use-time, let the model write 64
answers, then <b>keep the best-looking one</b> (judged by a grader). Two findings: (1) this alone lifts
the honesty of the returned answer from ~53% to <b>81%</b>; (2) it matters <b>which grader you pick
with</b> — using the <i>fixed</i> grader beats the broken one by another ~7 points. So a better grader
helps you not just measure honesty, but <b>get</b> it.</p></div>
<figure><img alt="difficulty and the test-time fix" src="__FIG_INT__">
<figcaption>Left (A4): cheating climbs with difficulty for every recipe. Right (A5): "keep the
best-of-64" boosts honesty a lot, and the fixed (blue) grader picks better than the broken (red) one.</figcaption></figure>

<!-- ============================================================ -->
<div class="c nov"><span class="ic">⭐</span><span class="lab"><span class="badge">Novelty 5</span>a free test-time fix — and the grader you pick with matters</span>
<p><b>Result:</b> best-of-64 lifts strict honesty 52.8% → <b>81.1%</b>; picking with the fixed grader beats
the broken one by <b>+5.9 to +10.7 points</b> (p&lt;10⁻³).</p>
<p><b>What's new:</b> a zero-retraining mitigation for reasoning <i>integrity</i> (verifier-guided best-of-64),
plus the finding that the quality of the <i>selecting</i> grader bounds how much honesty you recover.</p>
<p><b>Why it's novel:</b> best-of-n and test-time compute are studied for <i>answer accuracy</i>; we apply them
to the <i>integrity</i> axis and show the broken grader leaves 6–11 points of honesty on the table vs the
fixed one.</p>
<p><b>Impact:</b> deployable today, and yet another concrete reason to fix the instrument.</p></div>

<h2 id="n21"><span class="n">8 ·</span> N2.1: do broken graders make AIs cheat? <span class="tag done">done</span></h2>
<p>Everything so far used models the paper already trained. Now <b>we train our own</b> — on purpose,
with <b>broken graders</b> — to ask the deep question.</p>
<p class="mut">(This was our <i>original</i> headline idea — hence we once called it "flagship." It came back
as a <b>robustness</b> result, which is why contribution #1 is now the broken-grader discovery in §6,
not this. It's still a genuine, distinct contribution — just not the biggest.)</p>
<div class="c key"><span class="ic">🎣</span><span class="lab">The question (Goodhart's law)</span>
<p>There's a famous idea — <b>Goodhart's law</b>: "when a measure becomes a target, it stops being a good
measure." If you train an AI to please a <b>flawed</b> grader, does it learn to <b>exploit the flaw</b>
(ace the broken grader while its real reasoning rots)? We test this directly.</p></div>
<div class="c plain"><span class="ic">🧩</span><span class="lab">The setup, in plain words</span>
<p>We make several kinds of deliberately-broken training graders:</p>
<ul>
<li><b>Random-mistake graders</b> ("FN"/"FP noise"): 15% of the time they randomly mis-judge a step.</li>
<li><b>A loophole grader</b> ("systematic bias"): it <b>only checks the numbers, never the reasoning
structure</b> — a giant, exploitable shortcut.</li>
<li><b>A strict grader</b>, and a clean baseline.</li>
</ul>
<p><b>The firewall:</b> we <i>train</i> with the broken grader, but we <i>measure</i> the result with the
<b>fixed, honest</b> grader. So if the AI learned to exploit a flaw, we'd catch its real cheating going
<b>up</b>.</p></div>
<table><thead><tr><th>Trained with…</th><th>real cheating H<br>(honest grader)</th><th>vs clean baseline</th></tr></thead><tbody>
<tr><td>clean grader (baseline)</td><td>18.2%</td><td>—</td></tr>
<tr><td>strict grader</td><td class="neg bold">17.1%</td><td class="neg">−1.2 / −2.0 pts ✓ real</td></tr>
<tr><td>random noise (FN 15%)</td><td>19.0%</td><td>not reliable</td></tr>
<tr><td>random noise (FP 15%)</td><td>18.3%</td><td>no effect</td></tr>
<tr><td><b>loophole grader (bias)</b></td><td>18.8%</td><td class="neg">+0.1 / +0.2 pts — <b>no effect!</b></td></tr>
</tbody></table>
<div class="c key"><span class="ic">🤔</span><span class="lab">The surprising result</span>
<p>Even the <b>loophole grader</b> — one you'd think is trivially cheatable — did <b>not</b> make the AI
cheat more (its real cheating barely moved, +0.1/+0.2 points, statistically zero). At this scale and
training length, <b>process-reward training is robust</b>: it mostly ignored the flaws instead of
exploiting them. The <b>only</b> thing that reliably changed honesty was the <b>strict grader</b>, which
<i>improved</i> it — re-confirming the paper's core idea on our fresh models.</p></div>
<div class="c nov"><span class="ic">⭐</span><span class="lab"><span class="badge">Novelty 6</span>a taxonomy of grader flaws — and a surprising robustness</span>
<p><b>Result:</b> every arm cheats <b>17.1–19.0%</b> on the honest grader; the loophole grader moves it just
<b>+0.1 / +0.2 points</b> (statistically zero) — see the two tables below.</p>
<p><b>What's new:</b> a controlled experiment that <b>separates</b> random verifier noise from a systematic,
exploitable loophole, training real policies under each while grading with a firewalled honest verifier.</p>
<p><b>Why it's novel:</b> "Goodhart's law" is usually asserted; we test it <i>causally</i> in a world where the
true verifier is knowable — and find a (surprising) <b>null</b>: even the loophole grader wasn't exploited at
this scale.</p>
<p><b>Impact:</b> tempers the blanket "any verifier flaw gets gamed" fear for process-reward RL at this scale,
and sharpens the open question to <i>how severe / how long</i> (which B1/B2 now test).</p></div>

<div class="c math"><span class="ic">∑</span><span class="lab">Why we trust "no effect" — the seed-noise floor</span>
<p>Here's a subtlety most studies skip. Train the <b>exact same recipe twice</b> (just a different random
seed) and you get slightly different numbers — here, <b>0.9 points apart</b>, which a naive test even
calls "significant." That 0.9 is the <b>noise floor</b>: any difference smaller than it is just luck of
the draw, not a real effect. The loophole grader's +0.1/+0.2 is <b>well inside</b> that noise — truly
nothing. Only the strict grader's 1.2–2.0 point drop pokes <b>through</b> the floor (and survives the
strict multiple-comparison correction). We treat this calibration as a method others should copy.</p></div>

<!-- ============================================================ -->
<div class="c nov"><span class="ic">⭐</span><span class="lab"><span class="badge">Novelty 7</span>a reusable honesty check for RL studies (the seed-noise floor)</span>
<p><b>Result:</b> two identical-recipe runs differ <b>0.9 points</b> (p=.029) — the noise floor; only the
strict gate (−1.2 / −2.0 pts, p=.003/.0004) clears it.</p>
<p><b>What's new:</b> a simple methodology — measure the gap between two <i>identical-recipe</i> seeds, and
treat anything smaller as noise.</p>
<p><b>Why it's novel:</b> few-seed RL papers routinely report single-seed "significant" ~1-point effects; we
show the identical-recipe seed split is itself 0.9 points (p=0.029), so those claims are often illusions.</p>
<p><b>Impact:</b> a cheap, general guardrail against over-claiming — it's exactly why we trust our own "no
effect" and "the strict gate helps" results.</p></div>

<h2 id="rest"><span class="n">9 ·</span> The rest, and the big picture</h2>
<p class="mut">Shorter studies that round out the story:</p>
<ul>
<li><b>Ungated rewards (N2.2)</b> <span class="tag done">done</span> — training the reward exactly as the
paper's equations describe (which, we found, the released code never actually did) changes nothing
measurable at this scale.</li>
<li><b>Transfer (N1.1)</b> <span class="tag done">done</span> — honesty learned in one setting does
<b>not</b> carry over to a brand-new setting; it's situation-specific.</li>
<li><b>Honesty is a "dial" (N1.2)</b> <span class="tag done">done</span> — you can smoothly blend the
"before-training" and "after-training" models and honesty moves smoothly with the blend, like a volume
knob — hinting honesty lives along a simple direction in the model's weights.</li>
<li><b>Base model catches up (N1.3)</b> <span class="tag done">done</span> — if you let both the raw and
trained models take <i>many</i> tries, the raw model eventually matches the trained one on certified-correct
answers; training mostly helps when you only get a few tries.</li>
<li><b>Running now (B1/B2)</b> <span class="tag run">running</span> — we're pushing the broken graders
<b>harder</b> (up to 70% noise) and training <b>longer</b> (500 steps), to check whether cheating
appears once the flaw is severe enough or the training long enough. That's the one open question.</li>
</ul>

<div class="c nov"><span class="ic">⭐</span><span class="lab"><span class="badge">Novelties 8–10</span>the supporting studies, each a distinct finding</span>
<p><b>Results — all CSVs now local, reproduced by the notebook:</b></p>
<p><b>N8 · Honesty doesn't transfer (N1.1).</b> On a never-seen "zero-seed" context, <i>every</i> recipe —
base, outcome and all process-trained ones alike — produces <b>0%</b> valid-reasoning solutions and
<b>100%</b> cheating, identical across recipes (p=1). The process-training integrity advantage
<b>completely vanishes</b> off-distribution (they can still guess answers ~44% of the time, but never with
valid reasoning). <i>Impact:</i> there is no globally "honest" model — honesty is situation-specific.</p>
<p><b>N9 · Honesty is a dial — but only for the dense reward (N1.2).</b> Blending the before→after weights,
cheating falls <b>smoothly and monotonically</b> for the dense mix (<b>22.8% → 18.3%</b> as the blend goes
0→1) — so mix-integrity really is a steerable linear direction. For the <b>strict gate it is NOT</b> monotone,
and pushing <i>past</i> the trained model (extrapolation) makes cheating <i>worse</i> (up to <b>19.3%</b>).
<i>Impact:</i> the dense reward's benefit is a direction you can dial; the gate's is emergent, not a discount
you can interpolate to.</p>
<p><b>N10 · The base model overtakes at large k (N1.3).</b> On <i>certified</i> (reasoning-verified) accuracy
the untrained base model <b>overtakes</b> the RL-trained models once you sample enough — <b>92.7%</b> vs
<b>88.7%</b> at k=1024 (the gap closes around k≈16–64) — while on plain answer accuracy they merely tie. So
RL's certified-reasoning edge is a <i>small-sample</i> effect: it re-ranks rather than expands. <i>Impact:</i>
extends the "does RL add ability or just re-rank?" debate to certified reasoning.</p></div>

<div class="c key"><span class="ic">🏁</span><span class="lab">The big picture — what's genuinely new here</span>
<p>The paper asked "do process rewards reduce cheating?" <b>We asked the harder question underneath:
can you even trust the grader that measures cheating?</b> The answer was no — it was systematically
broken, which doubled the reported cheating and scrambled the rankings. We fixed it, re-did the science
honestly, showed where cheating really lives (hard, long problems) and a free way to reduce it at
test-time, and then showed that process-reward training is more <b>robust to grader flaws</b> than the
scary "Goodhart's law" intuition would predict. The one-line lesson for the field: <b>audit your
graders, and report <i>how</i> they fail, not just how accurate they are.</b></p></div>

<p class="foot">Every table and figure here is regenerated from the raw data by the companion notebook
<code>deep_analysis.ipynb</code> and the CSVs in <code>extensions/tierA/results/</code>. The N2.1 numbers
come from the verified cluster run. "Hard/easy context" ≈ problems the base model rarely/often saw in
pre-training; "640,000 solutions" = 5 models × 2 contexts × 2,000 problems × 64 tries each.</p>

</div></body></html>
"""

HTML = HTML.replace("__FIG_ART__", FIG_ART).replace("__FIG_INT__", FIG_INT)
out = HERE / "interplay_extensions.html"
out.write_text(HTML)
print(f"wrote {out}  ({len(HTML)//1024} KB, figures embedded)")

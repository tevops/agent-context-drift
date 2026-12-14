---
title: "An illustrative Markov model of context drift in agent loops"
---

# An illustrative Markov model of context drift in agent loops

For a lot of us, llm-based tools are a part of a daily routine and while as models they are already in the realm of uninterpretable ones, still - like snake oil, every now and then a new method is rising claiming to save us from all the evil that might happen to us, and promising one more step towards autonomous task completion. Not that agents don't, they do successfully every now and then, (see [Vending-Bench, Backlund & Petersson, 2025](https://arxiv.org/abs/2502.15840)) . However, On a parallel note,  Across 23,392 runs of ten models, reliability fell faster than linearly as tasks got longer ([Reliability Science Framework, 2026](https://arxiv.org/abs/2603.29231)). While agents are improving fast, with the length of task they can handle doubling roughly every seven months, but success still falls off as tasks get longer ([Kwa et al., METR, NeurIPS 2025](https://arxiv.org/abs/2503.14499)). And models make more mistakes once their own earlier mistakes are sitting in their context ([Sinha et al., ICLR 2026](https://arxiv.org/abs/2509.09677)).

*Now, I like when things are simple, (the result of years of practicing the zen of python) and here is an illustrative modelling task exploring how exactly things can go bad. And although, I am not really good at math (and this fact doesn't prevent me from liking it), a mathematical approach seemed to be the best medium to illustrate this. Now, note that this is a deliberately tine model relying on two primary assumptions: mistakes in the context make the next mistake more likely (as they would if they were in the beginning - a bad/wrong instruction), and corrections can overshoot (one can verify this empirically by asking a non-fable model to fix a bug and getting back row.get('value', ''), a default that hides the missing key instead of fixing it). It is also honest about what a model this small can and cannot tell us.*

## In short

- **Small error rates don't decide the outcome; worst-case recovery does.** An agent that slips only 5% of the time from a clean context (roughly the best frontier models' rate on [BullshitBench](https://github.com/petergpt/bullshit-benchmark)) can still spiral away for good,
- **How you measure "badness" changes the story.** An unbounded score can run off to infinity; a bounded one always settles, and the only question is how bad the settled state is.
- **A longer context window is neither a cure nor a curse.** When what hurts is the share of the context that has gone wrong (one bad instruction in 100 matters less than one in 2), window length changes the outcome only a little. The worst case decides. In fixed-length contexts, accuracy falls as the share of misleading documents rises, with most of the drop in the first small fraction ([Gao, Chen & Huang, 2026](https://arxiv.org/abs/2605.10828)).
- **An agent can get stuck broken, but only if it tolerates errors before collapsing.** Then, once outside faults push it over, it stays broken after they drop back. If errors do most of their damage early, as one 2026 study finds, it always recovers. Both cases can be told apart by a simple fault-injection sweep.

This is an illustrative model with no real-agent data yet. It's meant to make these mechanisms precise enough to test, not to prove that real agents behave this way.

## Now to the toy model ... the setup

An agent keeps a **context window** holding its last L items. Each step it adds one new item, and the oldest one drops out ( "FIFO"). The new item is generated from whatever is currently in the window. Writing the window at step t as W<sub>t</sub> and the new item as X<sub>t</sub>:

$$
W_{t+1} = W_t[2{:}L] \,\Vert\, (X_t), \qquad X_t \sim P(\cdot \mid W_t)
$$

In other words: drop the first item, append the new one, and the new-new one's distribution depends on the current window.

To make "going wrong" measurable, the items are plain numbers and the task is simply *counting up*: `3 4 5 6` is on track, while `3 4 5 8` has skipped some numbers. (next token prediction). The one thing this example captures is **momentum**: a messed-up window makes the next item more likely to be messed up too.

The badness score is something **we** compute from outside, like a judge reading the transcript. The model itself never sees it, just as an LLM has no internal gauge saying "my context is drifting".



## Two ways to score a window

Take a window of 4 numbers. When it's on track, each number is one more than the one before. There are two natural ways to say how far off it is:

- **Missing numbers (κ, "kappa"):** how many numbers were skipped in total.
- **Breaks (b):** in how many places the counting jumped, however far.

| Window | Missing numbers κ | Breaks b | What happened |
|---|---|---|---|
| `3 4 5 6` | 0 | 0 | perfect |
| `3 4 5 7` | 1 | 1 | skipped 6 |
| `3 4 5 9` | 3 | 1 | one jump, skipping 6, 7 and 8 |
| `3 5 7 9` | 3 | 3 | three small jumps |
| `3 4 5 900` | 894 | 1 | one wild jump |

The last two rows show why the choice matters. Missing numbers treats one wild jump as a disaster and three small slips as mild; breaks says the opposite. Missing numbers can grow without limit; breaks can't, because 4 numbers only have 3 places between them where a jump can happen.

## Score 1: missing numbers (unbounded)

Missing numbers, κ, counts every number skipped between the smallest and the largest item in the window:

$$
\kappa = (\text{largest} - \text{smallest}) - (\text{number of items} - 1)
$$

For `3 4 5 9`: (9 − 3) − (4 − 1) = 3, the three skipped numbers 6, 7 and 8. There's no upper limit: one wild item, like the 900 in the table, makes κ huge.

To keep the maths simple, we treat each step as moving κ down by one (a recovery) or up by one (a slip); in the real window one wild item can make it jump further. Call the chance of recovering **p(κ)**. It gets smaller as the window gets messier. Two numbers matter:

- **p(0)**, the chance of a good step from a perfect window, and
- **p<sub>min</sub>**, the recovery chance in the worst case: what p(κ) levels off at for very messy windows.

The result is a clean threshold:

- If p<sub>min</sub> is **above ½**, recoveries eventually beat slips. The agent wobbles but keeps coming back to clean.
- If p<sub>min</sub> is **below ½**, slips win on average once things get messy, and κ grows without limit.

We set p(0) = 0.95, a 5% chance of a bad step from a perfect window. That figure comes from [BullshitBench v2](https://github.com/petergpt/bullshit-benchmark), which asks models nonsense questions and checks whether they push back: the best frontier models currently push back on about 90–95% of them, and most models do far worse. It's a proxy, not a measurement of p(0): the benchmark tests single questions with a false premise, not steps inside a long-running loop, and it measures pushback, which this model otherwise keeps separate from recovery (see "What the model leaves out"). Treat it as "the right order of magnitude for today's best models".

In simulation, with p(0) = 0.95: with p<sub>min</sub> = 0.6, the window is perfect about 93% of the time; with p<sub>min</sub> = 0.3, κ passes 8,000 after 20,000 steps and keeps climbing.

**The takeaway:** the 5% figure only describes the start. What happens in the long run is decided by how the agent behaves when things are already bad.

## Score 2: number of breaks (bounded)

Breaks, b, counts the places where the window jumps instead of stepping up by one, ignoring how big each jump is: `3 5 7 9` has three, `3 4 5 900` has just one. A window of L numbers has only L − 1 places between neighbours, so b can never exceed L − 1 (3, for a window of 4), however wild the numbers are.

What matters for the next step is the **share** of the window that is broken, b / (L − 1), not the raw count. One bad instruction among 100 is diluted by the 99 good ones; one bad instruction among 2 poisons half the prompt. So the chance of a good step slides from **q₀** on a clean window to **q<sub>min</sub>** on a fully broken one:

$$
q(b) = q_0 \left(\frac{q_{\min}}{q_0}\right)^{b/(L-1)}
$$

This mirrors Score 1: the same two numbers, how good the agent is on a clean window (q₀ = 0.95, as before, remember Bullshit Benchmark) and how good it is on a fully broken one (q<sub>min</sub>).

q<sub>min</sub> is a probability, so it lies between 0 and q₀ and can't be infinite. No measurement pins it down yet, so it is left free and swept below. At q<sub>min</sub> = 0, a fully broken window never produces a good step again and the agent stays stuck. At q<sub>min</sub> = q₀, errors have no pull at all.

Because b is boxed in, it can't run away. Over a long run it always settles into a stable long-run pattern, spending a predictable share of its time at each level (a *stationary distribution*). So the question changes from "does it blow up?" to "**where does it settle**: mostly clean, or mostly broken?" Two examples with a window of 8 (30,000 steps each):

| Worst-case odds q<sub>min</sub> | Average breaks | Time fully clean | Time fully broken |
|---|---|---|---|
| 0.5 (mild) | 0.76 of 7 | 58% | 0.1% |
| 0.1 (harsh) | 5.82 of 7 | 1.2% | 38% |

Where the agent starts doesn't matter: from a perfect window or a completely broken one, it ends up in the same long-run pattern (with q<sub>min</sub> = 0.2, the second half of a 400-step run averages 3.09 breaks from a clean start and 2.97 from a broken one).

![Breaks over time from a clean and a fully broken start, L = 8, q min = 0.2](figures/startpoint.png)

## The worst case decides; window length matters only a little

The phase diagram below shows the long-run share of the window that is broken, from 0 (always clean) to 1 (always fully broken), for different worst-case odds q<sub>min</sub> (horizontal) and window lengths (vertical). Blue means the agent stays mostly clean, orange means it ends up mostly broken, and the black line is the tipping point. Recall that q<sub>min</sub> is the chance of a good step from a fully broken window. The tipping point is the q<sub>min</sub> at which, in the long run, half of the window is broken on average. Below it, the window is on average more broken than clean. In plain terms, it is the least an agent must manage when everything has gone wrong if it is to stay mostly on track.

![Phase diagram: long-run share broken by q min and window length](figures/phase_diagram.png)

How to read it: going left to right (raising q<sub>min</sub>), the colour changes from orange to blue. Going bottom to top (a longer window), it barely changes.

In numbers: the tipping point is q<sub>min</sub> ≈ 0.14 for a 4-item window and q<sub>min</sub> ≈ 0.26 for a 32-item one.

The tipping point can be calculated. In a long window, the share broken f settles where each new step is broken as often as the window already is: f = 1 − q(f), where 1 − q(f) is the chance that the next step is broken when a share f of the window already is. Setting f = ½ gives it:

$$
q_{\min}^{*} = \frac{1}{4\,q_0} \approx 0.263 \quad (q_0 = 0.95)
$$

Shorter windows have no formula. Instead, the tipping point is computed exactly by tracking the probability of every possible pattern of breaks in the window (a Markov chain over those patterns):

| Window length L | 2 | 3 | 4 | 6 | 8 | 12 | → ∞ |
|---|---|---|---|---|---|---|---|
| Tipping point (q<sub>min</sub>) | 0.050 | 0.107 | 0.144 | 0.185 | 0.206 | 0.227 | 0.263 |

## Extension: can an agent get stuck in the broken state?

Sinha et al. measure self-conditioning by planting errors in a model's history at a chosen rate and checking how often it errs afterwards. Run as a sweep, the same experiment tests whether the loop has memory:

1. Inject outside faults at a rate x: on each step, with probability x, the item is wrong whatever the agent does (as when a tool returns garbage).
1. On the other steps, measure the agent's own error rate once it has settled.
1. Raise x step by step, then lower it again, keeping the window as it is between steps.

If the two sweeps trace the same curve, the loop has no memory: take the faults away and the agent recovers. If they split into a loop, it has memory: once pushed into the broken state, the agent stays there until the faults fall well below the level that broke it. That is *hysteresis*.

Both axes are things you can set or measure on a real agent, and nothing else needs to be assumed. Whether the loop appears depends only on the **shape** of the assumption: how the chance of a good step falls as the window fills with errors. The two shapes below share the same best case (95% on a clean window) and the same worst case (30% on a fully broken one).

![Fault-rate sweep: smooth slide gives one curve, S-shaped response gives a hysteresis loop](figures/fault_sweep.png)

- **Smooth slide** (panel B, the shape used in Score 2): the two sweeps coincide. The agent's errors rise steadily with the fault rate and fall back the same way.
- **S-shaped** (panel C): the agent shrugs off errors until about half its window is broken, then gives way. In a 120-item window it tips into the broken state at about 24% faults, but on the way down it recovers only at about 18%. In between, its state depends on its history. With a harsher worst case (5% instead of 30%), it never recovers, even with the faults switched off.

The grey points are the average calculation: the error rates where the share broken in the window reproduces itself. It gives a simple rule for when a loop is possible. If the chance of a good step drops fastest at the very first errors, as in the smooth slide, there is only ever one settled state and no loop. A loop needs the opposite shape: tolerance at first, then collapse. Gao, Chen & Huang (2026) report the first kind, with most of the damage done by the first small share of misleading documents, which would predict no loop.

The loop also needs a long window. In a short window, a chance run of good or bad steps knocks the agent from one state to the other, so the memory washes out:

| Window length | Recovers on the way down at | Largest gap between the sweeps |
|---|---|---|
| 30 | 22% faults (same as tipping) | 0.16 |
| 60 | 20% | 0.19 |
| 120 | 18% | 0.45 |

Caveat: the S-curve's midpoint (half broken) and steepness are chosen for illustration, so the 24% and 18% are not predictions. The two rules are general: a loop needs tolerance-then-collapse, and a long window. The test on real agents is Sinha et al.'s own setup run in both directions: plant errors at rising rates, then falling ones, and compare.

## Finite tasks: when does the agent stop?

Everything above is a long-run limit: the agent never stops. Real tasks end. An LLM stops by producing an end token, which depends on its context like any other token, so the stop belongs in the model as a rule on what has been written. Here a run starts at 3 and stops once the agent has written enough items from a stop set. An item counts however it was reached, because the agent can't tell a skip from a step. Each rule takes about 50 steps on a perfect run, and the budget is 1,000 steps (window of 8, 1,000 runs per point).

| Stop rule | Perfect run | Mimics |
|---|---|---|
| 15 primes | 51 steps | stop items that slowly thin out |
| 5 powers of two | 62 steps | stop items that quickly become rare |
| 5 multiples of 10 | 48 steps | stop items spread evenly (baseline) |
| reach 50 | 48 steps | any big enough number counts as done, so a skip looks like progress |
| reach 50, last 3 in order | 48 steps | the same, plus a check that only a coherent ending may stop |

![Stop rules: run length, runs that never stop, runs that stop clean, against q min](figures/stop_rules.png)

With harsh worst-case odds (q<sub>min</sub> = 0.05):

- **Powers of two make tasks endless.** The median run is 5.3 times as long as a perfect one, and 41% never stop within the budget: a run that drifts past a power of two has to reach the next one, twice as far away.
- **"Reach 50" makes tasks short.** The median run takes 0.6 of a perfect run, because every skip counts as progress. The agent finishes early by skipping work.
- **The check costs time but buys little.** Requiring the last 3 items to be in order makes harsh runs 2.8 times as long, yet they stop on a clean window no more often (9%), because older breaks are still in the window.
- **Evenly spread stop items are neutral** (multiples of 10: 1.0 times), and primes thin out too slowly over 50 steps to matter (1.1 times).

The stop rule changes how long a task takes, from 0.6 to 5 times, but not how often a finished run can be trusted. In every rule, the share of runs that stop on a clean window rises from about 10% to about 70% as q<sub>min</sub> goes from 0.05 to 0.95. It is set by the worst-case odds, as in the long-run results. Even at the best odds it stays near 70%, because a 5% slip rate leaves a break somewhere in an 8-item window about 30% of the time.

## How this might map to real agents

The general shape matches what has been documented as **context rot**: across 18 models, output quality becomes less reliable as input gets longer, even on simple tasks and well before the window is full ([Hong, Troynikov & Huber, Chroma, 2025](https://research.trychroma.com/context-rot)). Models also make worse use of information placed in the middle of long inputs ([Liu et al., 2024, "Lost in the Middle"](https://arxiv.org/abs/2307.03172)), a plausible reason why recovery gets harder as the window fills with junk. Those two studies vary how long the input is, not how much of the agent's *own* bad output has piled up.

The most direct evidence is [Sinha et al. (ICLR 2026)](https://arxiv.org/abs/2509.09677): models become more likely to make mistakes when their context contains their own earlier errors, an effect they call *self-conditioning*, and it does not go away with bigger models (models that reason before answering are affected less). That is exactly the momentum this model assumes. What their data doesn't yet tell us is the *shape* of the effect: how the odds of a good step fall as the share of errors grows, and how low they get when the context is mostly errors (q<sub>min</sub>).

<details markdown="1">
<summary>What would this mean for people building agents?</summary>

For an agent that runs for hours, **if** this model captures something real (still untested), it would suggest:

- **Measure how your agent behaves once it's already off track**, not just its average error rate. The worst-case recovery decides the long run.
- **A bigger context window is not the fix.** It neither saves nor dooms you; what matters is how the agent copes when much of its context has gone wrong.
- **After a big mistake, start fresh:** restart with a fresh context. If the agent has the kind of memory described above, removing the cause of the errors is not enough to bring it back.
- **Test your agent in both directions.** Inject faults at rising, then falling rates; if errors stay high on the way down, the agent has memory of past failures.

These are hypotheses to test on real agents, not established advice.

</details>

## What the model leaves out

1. **Kinds of mistake.** Real agent errors (wrong tool, wrong file) are categories, not distances; "how big is the gap" doesn't apply.
1. **Mistakes that poison everything.** Some errors (a wrong fact the whole task depends on) do damage regardless of how diluted they are. The model treats all errors alike and lets the share decide.
1. **The outside world.** Agents' actions change things, sometimes irreversibly, whether or not the transcript looks coherent.
1. **System design.** A common fix in practice is to hand subtasks to sub-agents with fresh contexts, which resets badness instead of recovering from it; one window can't represent that.
1. **Choosing between actions.** Picking the wrong tool is a choice among options, not a draw from an ordered list.
1. **When the task ends.** The stop rules above end a run on what was written, never on the agent's own sense that it is done. A stop token whose chance rises as the window gets messier would add premature stops, and is not modelled.

Two other mechanisms are left out on purpose and kept separate from recovery: **pushback** (the model stopping because the premise is broken, which would end the run) and **grounding** (outside checks such as tool results, which correct errors from outside the loop with their own reliability).

## Related work, and what may be new

The core problem is old. In imitation learning, small per-step error rates are known to compound over a long run: a policy that errs with rate ε can incur cost growing like T²ε over T steps ([Ross & Bagnell, 2010](https://proceedings.mlr.press/v9/ross10a)), which motivated the DAgger algorithm ([Ross, Gordon & Bagnell, 2011](https://arxiv.org/abs/1011.0686)). In sequence models the same issue is called exposure bias ([Bengio et al., 2015](https://arxiv.org/abs/1506.03099)).

Markov chains have also been used around hallucination, in two different ways:

- **As a decoding tool**, not a model of how things evolve: [Wu et al. (2024)](https://arxiv.org/abs/2410.20340) use one to estimate how much each context token matters, and use that to reduce hallucination while generating.
- **As a model of errors spreading between agents**: [Singh & Pawar (2026)](https://arxiv.org/abs/2608.14588) track a hallucination through a multi-agent pipeline as a four-state chain with measured escape rates at each handoff, and [Jamshidi et al. (2026)](https://arxiv.org/abs/2606.07937) model hallucination across a chain of agents as a random process that can grow, shrink or recover. This model instead looks at errors feeding on themselves *within* one agent's sliding window.

On measurement, the best-known evidence comes from METR ([Kwa et al., NeurIPS 2025](https://arxiv.org/abs/2503.14499)): across models released since 2019, the chance of success falls steadily as tasks get longer, and the task length at which a model succeeds half the time has doubled about every seven months. [Laban et al. (ICLR 2026)](https://arxiv.org/abs/2505.06120) ran over 200,000 simulated conversations and found performance 39% lower when a task is given over several turns rather than all at once. Once a model takes a wrong turn, it rarely recovers, which is the no-recovery regime this model describes. This model asks what happens when per-step reliability is *not* fixed but drops as errors pile up, which predicts decay faster than geometric, consistent with the faster-than-linear decline in the 2026 reliability study. [Sinha et al. (ICLR 2026)](https://arxiv.org/abs/2509.09677) measured that drop directly; this model asks what it implies over a long run.

What may be less covered:

- showing that a bounded vs an unbounded badness score changes the qualitative behaviour;
- showing that when errors act through their share of the context, the worst-case odds decide the outcome and window length matters only a little;
- a fault-injection sweep, with only measurable axes, that tests whether an agent can get stuck broken, and the two conditions for it (tolerance then collapse, and a long window);
- keeping recovery, pushback and grounding as three separate mechanisms.

None of this counts as a contribution until it's tested on real agents: replace the synthetic score with a measured one on real transcripts, and check whether real recovery curves look like the ones assumed here.

## Reproduce

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest            # checks the main numbers quoted on this page
cd src
python kappa_regimes.py
python startpoint.py
python phase_diagram.py
python fault_sweep.py
python stop_rules.py
```

Full derivations and proofs are in the paper: [paper/model.pdf](https://github.com/tevops/agent-context-drift/blob/main/paper/model.pdf).

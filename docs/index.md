---
title: "An illustrative Markov model of context drift in agent loops"
---

# An illustrative Markov model of context drift in agent loops

LLM agents get worse the longer they run, and not because API calls are slow: what matters is how many steps they take. In a 2026 study of nine models, agents that almost always solved a two-step tool-use task collapsed within sixteen steps ([Mittal, 2026](https://arxiv.org/abs/2609.01660)). Across 23,392 runs of ten models, reliability fell faster than linearly as tasks got longer ([Reliability Science Framework, 2026](https://arxiv.org/abs/2603.29231)). Agents are improving fast, with the length of task they can handle doubling roughly every 3.6 months, but success still falls off as tasks get longer ([METR, November 2026](https://x.com/METR_Evals/status/2123865030542364965)). And models make more mistakes once their own earlier mistakes are sitting in their context ([Sinha et al., ICLR 2026](https://arxiv.org/abs/2509.09677)).

*This is a deliberately tiny model of two reasons why: mistakes in the context make the next mistake more likely, and corrections can overshoot. It is also honest about what a model this small can and cannot tell us.*

## In short

- **Small error rates don't decide the outcome; worst-case recovery does.** An agent that slips only 5% of the time from a clean context (roughly the best frontier models' rate on [BullshitBench](https://github.com/petergpt/bullshit-benchmark)) can still spiral away for good, if its chance of recovering from a messy context falls below one half.
- **How you measure "badness" changes the story.** An unbounded score can run off to infinity; a bounded one always settles, and the only question is how bad the settled state is.
- **Whether a longer context window helps or hurts depends on one thing: does the agent react to how many errors have piled up, or to how bad things look on average?** If it's the number, a longer window ends up more broken, because it can hold enough errors at once to make recovery hopeless. If it's the average, a longer window smooths things out.
- **Overcorrection makes the loop oscillate.** A longer window resists small disturbances better, but a single big shock can tip it into a persistent oscillation that turning the "gain" back down doesn't fix.

This is an illustrative model with no real-agent data yet. It's meant to make these mechanisms precise enough to test, not to prove that real agents behave this way.

## The setup

An agent keeps a **context window** holding its last **L** items. Each step it adds one new item, and the oldest one drops out (first in, first out, or "FIFO"). The new item is generated from whatever is currently in the window. Writing the window at step t as W<sub>t</sub> and the new item as X<sub>t</sub>:

$$W_{t+1} = W_t[2{:}L] \,\Vert\, (X_t), \qquad X_t \sim P(\cdot \mid W_t).$$

In words: drop the first item, append the new one, and the new one's distribution depends on the current window.

To make "going wrong" measurable, the items are plain numbers and the task is simply *counting up*: `3 4 5 6` is on track, while `3 4 5 8` has skipped some numbers. The one thing this example captures is **momentum**: a messed-up window makes the next item more likely to be messed up too.

The badness score is something **we** compute from outside, like a judge reading the transcript. The model itself never sees it, just as an LLM has no internal gauge saying "my context is drifting".

<details markdown="1">
<summary>💡 Picture it: a whiteboard of sticky notes</summary>

Picture a whiteboard that fits exactly **L** sticky notes. Your job is to keep counting: every minute you write the next number on a new note, and to make room you pull off the oldest one.

You write each note by glancing at the board. If it reads `3 4 5 6`, writing 7 is easy. If it reads `3 4 7 8` (someone skipped 5 and 6), you're more likely to lose track too, and your wrong note then stays up for the next L minutes, confusing you further.

That's the whole model. The board is the agent's context window, the notes are its steps, and glancing at the board is how an LLM writes its next step from its context. The rest of these boxes stay on this same board.

</details>

## Two ways to score a window

Take a window of 4 numbers. When it's on track, each number is one more than the one before. There are two natural ways to say how far off it is:

- **Missing numbers (κ, "kappa"):** how many numbers were skipped in total.
- **Breaks (b):** in how many places the counting jumped, however far.

| Window | Missing numbers κ | Breaks b | What happened |
|---|:-:|:-:|---|
| `3 4 5 6` | 0 | 0 | perfect |
| `3 4 5 7` | 1 | 1 | skipped 6 |
| `3 4 5 9` | 3 | 1 | one jump, skipping 6, 7 and 8 |
| `3 5 7 9` | 3 | 3 | three small jumps |
| `3 4 5 900` | 894 | 1 | one wild jump |

The last two rows show why the choice matters. Missing numbers treats one wild jump as a disaster and three small slips as mild; breaks says the opposite. Missing numbers can grow without limit; breaks can't, because 4 numbers only have 3 places between them where a jump can happen.

## Score 1: missing numbers (unbounded)

Missing numbers, κ, counts every number skipped between the smallest and the largest item in the window:

> κ = (largest − smallest) − (number of items − 1)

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

<details markdown="1">
<summary>💡 On the board: why the worst case decides</summary>

On a clean board you write the right number 95 times out of 100. The messier the board, the more often you slip, down to some worst-case rate on a really messy board: that's **p<sub>min</sub>**.

Every right note helps tidy the board, and every wrong note makes it messier. If even on the messiest board you're right more than half the time, tidying wins in the long run and the board keeps coming back to clean. If you're right less than half the time once it's messy, every slip makes the next one likelier, and the board never recovers. Your 95% on a clean board doesn't help, because the board isn't clean any more.

</details>

## Score 2: number of breaks (bounded)

Breaks, b, counts the places where the window jumps instead of stepping up by one, ignoring how big each jump is: `3 5 7 9` has three, `3 4 5 900` has just one. A window of L numbers has only L − 1 places between neighbours, so b can never exceed L − 1 (3, for a window of 4), however wild the numbers are.

Call the chance of a good step when there are b breaks **q(b)**. Here we use q(b) = q<sub>0</sub> · decay<sup>b</sup>: every extra break multiplies the odds of a good step by "decay" (a number below 1). A decay near 1 means each break hurts only a little; a low decay means each break hurts a lot.

Because b is boxed in, it can't run away. Over a long run it always settles into a stable long-run pattern, spending a predictable share of its time at each level (a *stationary distribution*). So the question changes from "does it blow up?" to "**where does it settle**: mostly clean, or mostly broken?"

## When errors pile up, a longer window hurts

Here is the long-run average badness, scaled from 0 (always clean) to 1 (always maximally broken), for different decay values (horizontal) and window lengths (vertical):

![phase diagram](figures/phase_diagram.png)

Blue means the agent stays mostly clean in the long run, orange means it ends up mostly broken, and the black line marks where the window is half-broken on average. Read across a row: gentler decay (to the right) keeps the agent healthy. Read up a column: **at the same decay, longer windows are worse**. At decay 0.82, a 4-item window is 10% broken on average, an 8-item window 34%, and a 12-item window 84%. The reason is the worst case. A 4-item window can hold at most 3 breaks, and even then (at decay 0.82) the chance of a good step stays at 52%, above one half, so it always recovers. A 12-item window can pile up 11 breaks, which drops that chance to 11%, and from there it can't climb out. To stay healthy, longer windows need gentler decay.

This rests on one assumption: the odds of a good step depend on the *number* of breaks in the window. If they depended instead on the *share* of the window that's broken, the effect would be much weaker (in a quick check, 30% broken at length 4 rising only to 49% at length 16). Which one real agents follow is an open, testable question.

<details markdown="1">
<summary>💡 On the board: why a bigger board ends up messier</summary>

A small board fits 4 notes, so it can show at most 3 jumps at once. Even with all 3 up, you still write the right number about half the time (52%), so the jumps keep scrolling off and the board recovers.

A big board fits 12 notes, so up to 11 jumps can be on display at once. Facing that, you get it right only about 1 time in 10, so new jumps arrive faster than old ones scroll off, and the board stays a mess.

The small board isn't better at preventing mistakes. It just can't hold enough of them at once to make things hopeless.

</details>

Where the agent starts doesn't matter. From a perfect window or a completely broken one, it ends up in the same long-run pattern:

![start point independence](figures/startpoint.png)

## Extension: overcorrection makes the loop oscillate

So far, recovery always pushes toward clean. Real agents can also **overcorrect**: edit, revert, re-edit. A little damage provokes a fix bigger than needed, while a badly broken window gets thrown away and restarted rather than patched. Plotted against "how damaged the window is", the response rises and then falls: a hump. The FIFO window adds a delay, because the agent responds to the average of its last L steps, not just the latest one.

<details markdown="1">
<summary>💡 On the board: how overcorrecting makes it swing</summary>

Now change your habit. Instead of just carrying on from the board, you correct it: if the board looks worse than normal, your next note pushes hard the other way. You judge by the whole board, not just the last note.

Correct gently and the board settles. Correct too hard (a high gain g) and you overshoot, so now the board looks off the *other* way, so your next note overshoots back… The board starts swinging, and it's your own corrections doing it.

Judging by the whole board rather than the last note smooths out small wobbles, which is why a bigger board can at first handle harder corrections.

</details>

To model this, give each item a continuous severity s (still measured from outside), and let the next item depend on the window's average severity m:

$$s_{t+1} = m_t\, e^{\,g(1-m_t)}\,\eta_t, \qquad m_t = \frac{1}{L}\sum_{i=0}^{L-1} s_{t-i}.$$

Here **g** is the correction gain (how hard the agent overcorrects), and η is a small random factor of size σ that averages to 1. There's a steady state at s = 1 for every g. The question is whether it holds. The paper (Sec. 11) proves:

> **The steady state survives small disturbances exactly when g < L + 1.**

There's an intuitive reason. At the threshold, the pattern that takes over repeats every L + 1 steps. That's the one rhythm a window of L items can never see a full cycle of: any L consecutive values add up to exactly minus the one left out. The window's averaging can't cancel it out, so a gain of L + 1 is enough to keep it going.

<details markdown="1">
<summary>💡 Why exactly L + 1? A worked example</summary>

Take a board of 2 notes, and suppose how far off each note is follows a repeating rhythm: **+1, +1, −2, +1, +1, −2, …** Over each cycle of 3 notes it adds up to zero.

Now look at any 2 neighbouring notes: (+1, +1) adds to +2, (+1, −2) adds to −1, (−2, +1) adds to −1. Each time, that's exactly minus the note that comes next. So the board always shows the opposite of what's coming. An overcorrecting writer pushes against what the board shows, and with a gain of exactly 3 (= L + 1), that push writes the next beat of the rhythm perfectly. The rhythm feeds itself.

With a board of L notes, the same thing works for a rhythm of L + 1 notes. Hence the threshold g = L + 1.

</details>

So against *small* disturbances, a longer window tolerates more overcorrection. That looks like it contradicts the earlier section, where a longer window was the weak spot, but the two parts make one different assumption:

- **Earlier**, the odds of a good step depend on the **number** of errors in the window. A bigger window can hold more errors, so it can hold more harm.
- **Here**, the agent reacts to the **average** of the window. A bigger window dilutes any single swing.

That one choice flips the direction. (Earlier we saw the same thing from the other side: make the first model react to the *share* of errors instead of their number, and "longer is worse" mostly disappears.) So whether a longer window helps or hurts depends on whether an agent reacts to **how much junk has piled up** or to **how bad things look on average**, which is something to measure on real agents.

And even here, the extra tolerance is only half the story:

![bifurcation diagram](figures/bifurcation.png)

With a one-item window (L = 1, left), it's the textbook picture: at g = 2 the steady state splits gently into an up-down oscillation, which then keeps splitting into more complex ones. With a 4-item window (right), it's different. With no noise (top), nothing happens until exactly g = 5, and then the loop jumps straight into a large oscillation. With just 5% noise (bottom), the jump comes early, at about g = 4.45.

![onset of oscillation](figures/onset.png)

The reason is **hysteresis**: below the threshold, the calm state and a large oscillation both exist, and which one you get depends on history. Small disturbances die out (solid lines), but a big enough shock (dashed lines) tips the loop into the oscillation, and it stays there. The range where both are possible widens with window length: an oscillation can be sustained from about 0.97 × (L + 1) for L = 2, 0.79 × for L = 4, 0.66 × for L = 8, and 0.58 × for L = 12.

<details markdown="1">
<summary>💡 On the board: why easing off doesn't stop the swinging</summary>

Once the board is swinging, it's full of notes from the swing itself, and those keep provoking more overcorrection. Easing off a little isn't enough to break the cycle. You have to ease off a lot, or wipe the board and start fresh.

That's hysteresis: whether the board is calm or swinging depends on its history, not just on how hard you're correcting right now. A bigger board shrugs off small slips better, but once it's swinging, it keeps swinging over a wider range of settings.

</details>

So in this model, a longer window is a mixed blessing. It takes more overcorrection to start oscillating from calm, but relatively less to keep an oscillation going once a shock has started one. The onset is a sudden jump, not a gradual drift, and once the loop is oscillating, easing the gain back to just below the threshold doesn't stop it.

Caveats: at high gain the low points of the oscillation hit a tiny floor (10⁻¹²) used to keep severity positive, so how deep they go is an artefact (the threshold and the hysteresis range don't depend on it). The hysteresis range comes from a finite search and could extend further. We make no claims about the more complex behaviour under noise. The hump shape itself is an assumption, not a measurement.

## How this might map to real agents

The general shape matches what has been documented as **context rot**: across 18 models, output quality becomes less reliable as input gets longer, even on simple tasks and well before the window is full ([Hong, Troynikov & Huber, Chroma, 2025](https://research.trychroma.com/context-rot)). Models also make worse use of information placed in the middle of long inputs ([Liu et al., 2024, "Lost in the Middle"](https://arxiv.org/abs/2307.03172)), a plausible reason why recovery gets harder as the window fills with junk. Those two studies vary how long the input is, not how much of the agent's *own* bad output has piled up. The most direct evidence is [Sinha et al. (ICLR 2026)](https://arxiv.org/abs/2509.09677): models become more likely to make mistakes when their context contains their own earlier errors, an effect they call *self-conditioning*, and it does not go away with bigger models (models that reason before answering are affected less). That is exactly the momentum this model assumes. What their data doesn't yet tell us is the *shape* of the effect: whether it depends on the number of errors or their share, and whether it ever drops below the one-half threshold.

<details markdown="1">
<summary>💡 What would this mean for people building agents?</summary>

For an agent that runs for hours, **if** this model captures something real (still untested), it would suggest:

- **Measure how your agent behaves once it's already off track**, not just its average error rate. The worst-case recovery decides the long run.
- **Bigger context isn't automatically safer.** A longer window can hold enough junk at once to make recovery hopeless.
- **After a big mistake, wipe the board:** restart with a fresh context instead of easing off. In the oscillating regime, softening the corrections a little doesn't bring it back.
- **Be wary of aggressive self-correction loops.** Correcting harder than the situation needs is exactly what produces the swings.

These are hypotheses to test on real agents, not established advice.

</details>

## What the model leaves out

1. **Kinds of mistake.** Real agent errors (wrong tool, wrong file) are categories, not distances; "how big is the gap" doesn't apply.
2. **The outside world.** Agents' actions change things, sometimes irreversibly, whether or not the transcript looks coherent.
3. **System design.** A common fix in practice is to hand subtasks to sub-agents with fresh contexts, which resets badness instead of recovering from it; one window can't represent that.
4. **Choosing between actions.** Picking the wrong tool is a choice among options, not a draw from an ordered list.

Two other mechanisms are left out on purpose and kept separate from recovery: **pushback** (the model stopping because the premise is broken, which would end the run) and **grounding** (outside checks such as tool results, which correct errors from outside the loop with their own reliability).

## Related work, and what may be new

The core problem is old. In imitation learning, small per-step error rates are known to compound over a long run: a policy that errs with rate ε can incur cost growing like T²ε over T steps ([Ross & Bagnell, 2010](https://proceedings.mlr.press/v9/ross10a)), which motivated the DAgger algorithm ([Ross, Gordon & Bagnell, 2011](https://arxiv.org/abs/1011.0686)). In sequence models the same issue is called exposure bias ([Bengio et al., 2015](https://arxiv.org/abs/1506.03099)).

Markov chains have also been used around hallucination, in two different ways:

- **As a decoding tool**, not a model of how things evolve: [Wu et al. (2024)](https://arxiv.org/abs/2410.20340) use one to estimate how much each context token matters, and use that to reduce hallucination while generating.
- **As a model of errors spreading**: [Singh & Pawar (2026)](https://arxiv.org/abs/2608.14588) track a hallucination through a multi-agent pipeline as a four-state chain with measured escape rates at each handoff, and [Jamshidi et al. (2026)](https://arxiv.org/abs/2606.07937) model hallucination across a chain of agents as a random process that can grow, shrink or recover.

The closest measurements of long-run decay are [Mittal (2026)](https://arxiv.org/abs/2609.01660), who fit agent success with a fixed per-step reliability, so success shrinks geometrically with the number of steps. This model asks what happens when per-step reliability is *not* fixed but drops as errors pile up, which predicts decay faster than geometric, consistent with the faster-than-linear decline reported by the 2026 reliability study above. The closest empirical work on the mechanism is [Sinha et al. (ICLR 2026)](https://arxiv.org/abs/2509.09677), who measured self-conditioning directly (see above); this model can be read as asking what their effect implies over a long run. Among models, the closest are the last two above. Both model errors passing *between* agents; this model looks at errors feeding on themselves *within* one agent's sliding window. What may be less covered:

- showing that a bounded vs an unbounded badness score changes the qualitative behaviour;
- the decay-vs-window-length boundary, and the finding that whether a longer window helps or hurts hinges on whether errors act through their number or their average;
- the exact overcorrection threshold g = L + 1, and the hysteresis below it that widens with window length;
- keeping recovery, pushback and grounding as three separate mechanisms.

None of this counts as a contribution until it's tested on real agents: replace the synthetic score with a measured one on real transcripts, and check whether real recovery curves look like the ones assumed here.

## Reproduce

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest          # checks the main numbers quoted on this page
cd src
python kappa_regimes.py
python startpoint.py
python phase_diagram.py
python bifurcation.py
```

Full derivations and proofs are in [`paper/model.pdf`](https://github.com/tevops/agent-context-drift/blob/main/paper/model.pdf).

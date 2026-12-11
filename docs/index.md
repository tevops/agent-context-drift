---
title: "A toy Markov model of context drift in agent loops"
---

# A toy Markov model of context drift in agent loops

*Long-running LLM agents tend to get worse the longer they run. This is a deliberately tiny model of one reason why, a bad context making the next step more likely to be bad, and of what such a model can and cannot tell us.*

## In short

- **Small error rates don't decide the outcome; worst-case recovery does.** An agent that slips only 5% of the time from a clean context (roughly the best frontier models' rate on [BullshitBench](https://github.com/petergpt/bullshit-benchmark)) can still spiral away for good, if its chance of recovering from a messy context falls below one half.
- **How you measure "badness" changes the story.** An unbounded score can run off to infinity; a bounded one always settles, and the only question is how bad the settled state is.
- **At the same per-step recovery behaviour, a longer context window ends up more broken**, because it has room to hold more errors, and every error held makes the next step worse.
- **Overcorrection makes the loop oscillate, and longer windows make that worse in a sneaky way.** They resist small disturbances better, but a single big shock can tip them into a persistent oscillation that turning the "gain" back down doesn't fix.

This is a toy model with no real-agent data yet. It's meant to make these mechanisms precise enough to test, not to prove that real agents behave this way.

## The setup

An agent keeps a **context window** holding its last **L** items. Each step it adds one new item, and the oldest one drops out (first in, first out, or "FIFO"). The new item is generated from whatever is currently in the window. Writing the window at step t as W_t and the new item as X_t:

$$W_{t+1} = W_t[2{:}L] \,\Vert\, (X_t), \qquad X_t \sim P(\cdot \mid W_t).$$

In words: drop the first item, append the new one, and the new one's distribution depends on the current window.

To make "going wrong" measurable, the items are letters (treated as numbers: a = 1, b = 2, …) and the "correct pattern" is *no missing neighbours*: `abcd` is good, `abce` is bad. The one thing the toy captures is **momentum**: a messed-up window makes the next item more likely to be messed up too.

The badness score is something **we** compute from outside, like a judge reading the transcript. The model itself never sees it, just as an LLM has no internal gauge saying "my context is drifting".

<details markdown="1">
<summary>💡 Imagine a whiteboard of sticky notes</summary>

Imagine a whiteboard that fits exactly **L** sticky notes. Every minute you write one new note, and you write it by looking at the notes already on the board. To make room, you pull off the oldest note.

If the notes on the board make sense, your new note probably makes sense too. If a few of them are nonsense, you're more likely to write nonsense as well, because you're taking your cue from the board. And once you've added a nonsense note, it sits there for the next L minutes, nudging every note after it.

That's the whole model. The board is the agent's context window, the notes are its steps, and "taking your cue from the board" is how an LLM generates from its context.

**Why letters?** Imagine the task is simply "keep writing the alphabet": a, b, c, d… It's the simplest task where "on track" and "off track" are obvious. A real agent's task is far richer, but the question is the same: is the transcript still on track?

</details>

## Score 1: how far the window has spread (unbounded)

**Span severity** counts the missing letters inside the window's range:

> κ = (largest − smallest) − (number of items − 1)

So `abcd` has κ = 0, and `abcf` has κ = 2 (d and e are missing). There's no upper limit: one wild item can make κ huge.

To keep the maths simple, we treat each step as moving κ down by one (a recovery) or up by one (a slip); in the real window one wild item can make it jump further. Call the chance of recovering **p(κ)**. It gets smaller as the window gets messier. Two numbers matter:

- **p(0)**, the chance of a good step from a perfect window, and
- **p_min**, the recovery chance in the worst case: what p(κ) levels off at for very messy windows.

The result is a clean threshold:

- If p_min is **above ½**, recoveries eventually beat slips. The agent wobbles but keeps coming back to clean.
- If p_min is **below ½**, slips win on average once things get messy, and κ grows without limit.

We set p(0) = 0.95, a 5% chance of a bad step from a perfect window. That figure comes from [BullshitBench v2](https://github.com/petergpt/bullshit-benchmark), which asks models nonsense questions and checks whether they push back: the best frontier models currently push back on about 90–95% of them, and most models do far worse. It's a proxy, not a measurement of p(0): the benchmark tests single questions with a false premise, not steps inside a long-running loop, and it measures pushback, which this model otherwise keeps separate from recovery (see "What the model leaves out"). Treat it as "the right order of magnitude for today's best models".

In simulation, with p(0) = 0.95: with p_min = 0.6, the window is perfect about 93% of the time; with p_min = 0.3, κ passes 8,000 after 20,000 steps and keeps climbing.

**The takeaway:** the 5% figure only describes the start. What happens in the long run is decided by how the agent behaves when things are already bad.

<details markdown="1">
<summary>💡 Imagine a staircase and a weighted coin</summary>

Imagine standing on a staircase above a safe floor. At every step you toss a coin: heads, you go down one stair (a recovery); tails, you go up one (a slip).

Near the floor the coin is heavily weighted toward heads: 95%. The higher you climb, the worse the coin gets, until it levels off at some worst-case weighting, **p_min**.

- If even the worst coin lands heads **more than half** the time, then wherever you are, you drift downward on average. Every climb eventually comes back to the floor.
- If the worst coin lands heads **less than half** the time, then once you're high enough, you drift upward on average, and you keep climbing forever. The great coin near the floor doesn't help, because you're no longer near the floor.

That's why the 95% doesn't decide the ending. It only describes the coin you get while things are still fine.

</details>

<details markdown="1">
<summary>💡 Imagine testing a driver with one photo: why BullshitBench is only a proxy</summary>

Imagine testing a driver by showing them a single photo of an obviously wrong road sign and asking whether they notice. A good driver almost always does. That tells you something real about their attention, but not how they'll drive three hours into a confusing trip, when their own earlier wrong turns are what's confusing them.

BullshitBench is the photo test: one nonsense question, does the model push back? This model is about the three-hour drive. The benchmark gives a sensible starting number (the best models notice about 19 times out of 20), but it isn't a measurement of the loop itself.

</details>

## Score 2: how many breaks the window has (bounded)

**Break count** b is the number of gaps in the window: `abcd` has b = 0, `abdf` has b = 2. Since a window of L items has only L − 1 spaces between items, b can never exceed L − 1, however wild the items are.

Call the chance of a good step when there are b breaks **q(b)**. Here we use q(b) = q₀ · decay^b: every extra break multiplies the odds of a good step by "decay" (a number below 1). A decay near 1 means each break hurts only a little; a low decay means each break hurts a lot.

Because b is boxed in, it can't run away. Over a long run it always settles into a stable long-run pattern, spending a predictable share of its time at each level (a *stationary distribution*). So the question changes from "does it blow up?" to "**where does it settle**: mostly clean, or mostly broken?"

<details markdown="1">
<summary>💡 Imagine a dog on a beach and a dog in a yard</summary>

Imagine two dogs. One is on an endless beach: it can wander off and never come back. The other is in a fenced yard: it can never leave, so the only interesting question is whether it spends most of its time by the door or in the far corner.

Score 1 is the dog on the beach: badness can grow without limit. Score 2 is the dog in the yard: badness is capped, so it always settles somewhere, and the question becomes *where*.

Same agent, same behaviour, but which score you pick changes what you can even ask about it.

</details>

## Longer windows end up more broken

Here is the long-run average badness, scaled from 0 (always clean) to 1 (always maximally broken), for different decay values (horizontal) and window lengths (vertical):

![phase diagram](figures/phase_diagram.png)

The black line marks where the window is half-broken on average. Read across a row: gentler decay (to the right) keeps the agent healthy. Read up a column: **at the same decay, longer windows are worse**. At decay 0.82, a 4-item window is 10% broken on average, an 8-item window 34%, and a 12-item window 84%. A longer window has room for more breaks, and since every break lowers the odds of the next good step, more room means a deeper hole. To stay healthy, longer windows need gentler decay.

<details markdown="1">
<summary>💡 Imagine a backpack of stones, and how to read the chart</summary>

Imagine every mistake in the window is a stone in your backpack, and each stone you carry makes you more likely to trip and pick up another one. A small backpack only fits a few stones, so things never get very heavy; you trip, but you also shed stones as old ones fall out. A big backpack has room to fill up, and the fuller it gets, the more you trip, so the fuller it gets.

That's why, with the same "how much does each mistake hurt" setting, the longer window ends up more broken.

**How to read the chart:** each square is one combination of settings. Green means the agent stays mostly clean in the long run; red means it ends up mostly broken. Moving right means each mistake hurts less. Moving up means a longer window. The black line is the tipping point between the two.

</details>

Where the agent starts doesn't matter. From a perfect window or a completely broken one, it ends up in the same long-run pattern:

![start point independence](figures/startpoint.png)

<details markdown="1">
<summary>💡 Imagine dropping a marble into a bowl</summary>

Imagine dropping a marble into a bowl, once from the left rim and once from the right. It rolls around differently at first, but both times it ends up wobbling around the same bottom. The chart shows that: one run starts perfect, one starts completely broken, and after a short while you can't tell them apart.

</details>

## Extension: overcorrection makes the loop oscillate

So far, recovery always pushes toward clean. Real agents can also **overcorrect**: edit, revert, re-edit. A little damage provokes a fix bigger than needed, while a badly broken window gets thrown away and restarted rather than patched. Plotted against "how damaged the window is", the response rises and then falls: a hump. The FIFO window adds a delay, because the agent responds to the average of its last L steps, not just the latest one.

<details markdown="1">
<summary>💡 Imagine a shower where the hot water takes a while to arrive</summary>

Imagine a shower where the hot water takes a few seconds to arrive. It's too cold, so you turn the knob toward hot. Nothing happens yet, so you turn it more. Then the scalding water arrives, so you yank it toward cold, too far again. Now you're swinging between freezing and scalding, and it's your own corrections doing it.

Two things cause the swing: **how hard you turn the knob** (that's the gain g) and **the delay** (that's the window). Turn gently and you settle on a good temperature. Turn hard and you oscillate.

One difference from the shower: here the agent reacts to the *average* of its last L steps, like judging the water by the last few seconds rather than this instant. Averaging smooths out small wobbles, which is why a longer window can at first take a harder hand on the knob.

**Why a hump?** Imagine editing an essay. One typo, and you might rewrite the whole sentence: a bigger fix than needed. But if the essay is a total mess, you don't patch it, you start fresh, and your "response" to the mess drops back down. Small damage: big reaction. Huge damage: reset. Plotted, that rises and then falls, a hump.

</details>

To model this, give each item a continuous severity s (still measured from outside), and let the next item depend on the window's average severity m:

$$s_{t+1} = m_t\, e^{\,g(1-m_t)}\,\eta_t, \qquad m_t = \frac{1}{L}\sum_{i=0}^{L-1} s_{t-i}.$$

Here **g** is the correction gain (how hard the agent overcorrects), and η is a small random factor of size σ that averages to 1. There's a steady state at s = 1 for every g. The question is whether it holds. The paper (Sec. 11) proves:

> **The steady state survives small disturbances exactly when g < L + 1.**

There's an intuitive reason. At the threshold, the pattern that takes over repeats every L + 1 steps. That's the one rhythm a window of L items can never see a full cycle of: any L consecutive values add up to exactly minus the one left out. The window's averaging can't cancel it out, so a gain of L + 1 is enough to keep it going.

<details markdown="1">
<summary>💡 Imagine a window of two and the rhythm +1, +1, −2</summary>

Imagine the window holds 2 steps, and the agent's errors start following a repeating rhythm: **+1, +1, −2, +1, +1, −2, …** Over each cycle of 3 steps it adds up to zero.

Now look at any 2 neighbouring values: (+1, +1) adds to +2, (+1, −2) adds to −1, (−2, +1) adds to −1. Each time, that's exactly minus the value that comes next. So the window always "sees" the opposite of what's coming. An overcorrecting agent pushes against what it sees, and with a gain of exactly 3 (= L + 1), that push recreates the next beat of the rhythm perfectly. The rhythm feeds itself.

With a window of L steps, the same trick works for a rhythm of L + 1 steps. Hence the threshold g = L + 1.

</details>

So against *small* disturbances, a longer window tolerates more overcorrection. That's the opposite of the previous section, where a longer window was the weak spot. The simulations show it's only half the story, though:

![bifurcation diagram](figures/bifurcation.png)

With a one-item window (L = 1, left), it's the textbook picture: at g = 2 the steady state splits gently into an up-down oscillation, which then keeps splitting into more complex ones. With a 4-item window (right), it's different. With no noise (top), nothing happens until exactly g = 5, and then the loop jumps straight into a large oscillation. With just 5% noise (bottom), the jump comes early, at about g = 4.45.

![onset of oscillation](figures/onset.png)

The reason is **hysteresis**: below the threshold, the calm state and a large oscillation both exist, and which one you get depends on history. Small disturbances die out (solid lines), but a big enough shock (dashed lines) tips the loop into the oscillation, and it stays there. The range where both are possible widens with window length: an oscillation can be sustained from about 0.97 × (L + 1) for L = 2, 0.79 × for L = 4, 0.66 × for L = 8, and 0.58 × for L = 12.

<details markdown="1">
<summary>💡 Imagine a canoe</summary>

Imagine a canoe. Small waves rock it and it settles again. A big enough wave flips it, and a flipped canoe doesn't flip back just because the water calms down a bit. You need much calmer water, or someone to right it.

That's hysteresis: what state you're in depends on what happened before, not just on today's conditions. Here, "flipped" is the oscillating loop, and "calmer water" is a lower gain. A longer window is like a wider canoe: ripples are less likely to tip it, but once it's over, it stays over across a wider range of conditions.

</details>

So in this model, a longer window is a mixed blessing. It takes more overcorrection to start oscillating from calm, but relatively less to keep an oscillation going once a shock has started one. The onset is a sudden jump, not a gradual drift, and once the loop is oscillating, easing the gain back to just below the threshold doesn't stop it.

Caveats: at high gain the low points of the oscillation hit a tiny floor (10⁻¹²) used to keep severity positive, so how deep they go is an artefact (the threshold and the hysteresis range don't depend on it). The hysteresis range comes from a finite search and could extend further. We make no claims about the more complex behaviour under noise. The hump shape itself is an assumption, not a measurement.

## How this might map to real agents

The general shape matches what has been documented as **context rot**: across 18 models, output quality becomes less reliable as input gets longer, even on simple tasks and well before the window is full ([Hong, Troynikov & Huber, Chroma, 2025](https://research.trychroma.com/context-rot)). Models also make worse use of information placed in the middle of long inputs ([Liu et al., 2024, "Lost in the Middle"](https://arxiv.org/abs/2307.03172)), a plausible reason why recovery gets harder as the window fills with junk. But these studies vary how long the input is, not how much of the agent's *own* bad output has piled up, so they're suggestive rather than direct evidence for what's modelled here.

<details markdown="1">
<summary>💡 Imagine you build agents: what would this suggest?</summary>

Imagine you run an agent that works for hours. **If** this model captures something real (still untested), it would suggest:

- **Measure how your agent behaves once it's already off track**, not just its average error rate. The worst-case recovery decides the long run.
- **Bigger context isn't automatically safer.** A longer window can hold more accumulated junk.
- **After a big mistake, restart with a fresh context instead of easing off.** In the oscillating regime, softening the corrections a little doesn't bring it back.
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

<details markdown="1">
<summary>💡 Imagine a student driver who only watched perfect driving</summary>

Imagine a student driver who learned only by watching an expert drive perfectly. The first time they drift slightly out of their lane, they're somewhere the expert never was, so they've never seen how to recover from there. Their next move is more likely to be wrong, which takes them somewhere even less familiar.

That's compounding error, and it's why researchers have known for over a decade that small per-step mistakes can snowball over long runs. This model asks the same question about an agent reading its own transcript.

</details>

Markov chains have also been used around hallucination, in two different ways:

- **As a decoding tool**, not a model of how things evolve: [Wu et al. (2024)](https://arxiv.org/abs/2410.20340) use one to estimate how much each context token matters, and use that to reduce hallucination while generating.
- **As a model of errors spreading**: [Singh & Pawar (2026)](https://arxiv.org/abs/2608.14588) track a hallucination through a multi-agent pipeline as a four-state chain with measured escape rates at each handoff, and [Jamshidi et al. (2026)](https://arxiv.org/abs/2606.07937) model hallucination across a chain of agents as a random process that can grow, shrink or recover.

Those last two are the closest. Both model errors passing *between* agents; this model looks at errors feeding on themselves *within* one agent's sliding window. What may be less covered:

- showing that a bounded vs an unbounded badness score changes the qualitative behaviour;
- the decay-vs-window-length boundary, and the finding that longer windows end up more broken;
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

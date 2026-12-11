---
title: "A toy Markov model of context drift in agent loops"
---

# A toy Markov model of context drift in agent loops

*What a FIFO window, a gap-counting score, and a birth–death chain can and cannot tell us about why long-running LLM agents degrade.*

## The setup

An agent loop keeps a bounded context window of length **L**. Each step it appends one new item, drawn from a distribution that depends on what is currently in the window, and the oldest item falls out (FIFO). That is the whole process:

$$W_{t+1} = W_t[2{:}L] \,\Vert\, (X_t), \qquad X_t \sim P(\cdot \mid W_t).$$

To make "going wrong" measurable, items are letters and the "pattern" is *no missing neighbours*: `abcd` is good, `abce` is bad. This is deliberately a toy: it isolates **autoregressive momentum**, the way a corrupted context makes the next draw more likely to be corrupted too.

The score is an *external diagnostic*. The generating process never sees it, just as a model has no internal register saying "my context is rotting". We use it to characterise failure, not to drive correction.

## Two ways to score badness

**Span severity (unbounded)**, κ = (max − min) − (|W| − 1), counts missing letters in the window's span. It makes the window a birth–death chain on {0, 1, 2, …} with recovery probability p(κ) that decreases in κ.

- If recovery odds bottom out **above ½** at their worst, the chain has a stationary distribution: badness compounds locally but self-corrects.
- If they bottom out **below ½**, the sum ∑ ∏ (1−p)/p diverges and κ runs away to infinity, never returning to good.

In simulation (p(0) = 0.95, i.e. 5% chance of a bad draw from a perfect window): with a 0.60 floor the chain sits at κ = 0 about 94% of the time; with a 0.30 floor κ reaches roughly 8,000 after 20,000 steps and keeps climbing.

The key point: the 5% figure only sets the *starting slope*. The worst-case competence p_min decides the ending.

**Break count (bounded)**, b = number of gaps larger than 1, lives in {0, …, L−1}. A finite irreducible chain always has a stationary distribution, so the existence question disappears and is replaced by *where the mass sits*.

## Phase diagram

Sweeping the decay rate of q(b) = q₀·decay^b against window length L gives a boundary between "mostly healthy" and "saturated":

![phase diagram](figures/phase_diagram.png)

Longer windows tolerate slower decay before saturating, because the walk has further to travel. This is the bounded analogue of the p_min vs ½ threshold, except it is a boundary curve in two parameters, and it shifts *where* stationary mass concentrates rather than whether a steady state exists.

Starting point does not matter, which is ergodicity at work:

![start point independence](figures/startpoint.png)

## How this maps to real agents

The shape matches what has been documented as **context rot**: across 18 models, output quality becomes less reliable as input length grows, even on simple tasks and well before the window is full ([Hong, Troynikov & Huber, Chroma, 2025](https://research.trychroma.com/context-rot)). Positional bias in how models use long context ([Liu et al., 2024, "Lost in the Middle"](https://arxiv.org/abs/2307.03172)) is a natural real-world referent for why the recovery curve decays. Note that these studies vary input length, not an agent's own accumulated output, so they are suggestive rather than direct evidence for the self-reinforcement modelled here.

## What the model does *not* capture

1. **Scalar vs categorical failure.** Real agent errors (wrong tool, wrong file) have no natural "gap size".
2. **No environment.** Actions change world state, sometimes irreversibly, regardless of whether the text looks coherent.
3. **No architecture.** The strongest known mitigation is decomposition into fresh, isolated contexts, which resets severity rather than recovering it in place.
4. **No discrete action choice.** Tool-choice drift is a decision over categories, not a draw from an ordered alphabet.

Pushback (the model halting on a broken premise) and tool grounding are also left out on purpose. Pushback would be an absorbing state; grounding is a non-local, exogenous correction channel with its own reliability. They are different operators from self-generated recovery.

## Where this sits in the literature

The phenomenon is old. Compounding error under autoregressive rollout is a classic result of imitation-learning theory: a policy that errs with rate ε on the expert's states can incur cost growing as T²ε over a horizon T ([Ross & Bagnell, 2010](https://proceedings.mlr.press/v9/ross10a)), which motivated DAgger ([Ross, Gordon & Bagnell, 2011](https://arxiv.org/abs/1011.0686)). In sequence models the same issue is called exposure bias ([Bengio et al., 2015](https://arxiv.org/abs/1506.03099)).

Markov-chain language is also already used around hallucination, in two different ways:

- **As a decoding tool**, not a dynamics model: [Wu et al. (2024)](https://arxiv.org/abs/2410.20340) treat the last token as an absorbing state to estimate how much each context token contributes, then use that to reduce hallucination at decoding time.
- **As a model of error propagation**: [Singh & Pawar (2026)](https://arxiv.org/abs/2608.14588) model a hallucination's progress through a multi-agent pipeline as a four-state Markov chain with measured per-handoff escape probabilities, and [Jamshidi et al. (2026)](https://arxiv.org/abs/2606.07937) treat hallucination across sequential agent interactions as a stochastic process with amplification, attenuation and recovery.

So the framing is not new, and the last two are the closest neighbours. Both model propagation *between* agents; this model looks at self-reinforcement *within* one agent's sliding window. What may be less covered:

- comparing bounded vs unbounded severity metrics and showing the metric alone changes the qualitative dynamics;
- the (decay rate, L) phase boundary tied to FIFO window mechanics;
- separating recovery, pushback and grounding as three distinct operators.

To be a real contribution it needs empirical grounding: replace the synthetic score with a measured one on real model outputs and test whether real recovery curves look like the exponential decay assumed here.

## Extension: overcorrection makes the loop oscillate

The chains above have one genuine bifurcation (the p_min = ½ drift sign change), but they never oscillate, because recovery is monotone. Overcorrection (edit, revert, re-edit) is different: a little damage provokes a larger fix than needed, and a badly broken window gets abandoned and restarted rather than patched. That is a hump-shaped response, and the FIFO window turns it into a feedback loop with a delay.

The model gives each item a continuous severity s (still an outside diagnostic) and lets the next item depend on the window's mean severity m:

$$s_{t+1} = m_t\, e^{\,g(1-m_t)}\,\eta_t, \qquad m_t = \frac{1}{L}\sum_{i=0}^{L-1} s_{t-i},$$

with correction gain g and mean-one noise η of size σ. The steady state is s = 1 for every g. The result, proved in the paper (Sec. 11):

> **The steady state is stable exactly when g < L + 1.**

The reason is neat. At the threshold the unstable patterns repeat every L + 1 steps, which is the one rhythm a length-L window can never see whole: the sum of any L consecutive values is just minus the value left out. So the averaging can't damp it, and a gain of L + 1 is enough to sustain it. Against small disturbances, longer windows tolerate proportionally more overcorrection, the same direction as the phase diagram above. The simulations show that is only half the story.

![bifurcation diagram](figures/bifurcation.png)

With one-item memory (L = 1, left panels) it's the textbook picture: at g = 2 the steady state splits gently into a two-step oscillation, which then period-doubles. With a real window (L = 4, right panels) it's different. With no noise (top), nothing happens until exactly g = 5, and then the loop jumps straight into a large oscillation. With just 5% noise (bottom) the jump comes early, at about g = 4.45.

![onset of oscillation](figures/onset.png)

The reason is **hysteresis**. For any window longer than one item, a large oscillation coexists with the stable steady state below g = L + 1. Small disturbances die out, but a big enough shock (solid vs dashed lines) tips the loop into the oscillation, and it stays there. The band where both are possible widens with L: an oscillation can be sustained from about 0.97 × (L + 1) for L = 2, 0.79 × for L = 4, 0.66 × for L = 8 and 0.58 × for L = 12.

So in this model a longer window is a mixed blessing: it takes more overcorrection to start oscillating from rest, but relatively less to keep an oscillation going once a shock has started it, and the onset is a sudden jump rather than a gradual drift. Once the loop is oscillating, turning the gain down just below the threshold doesn't fix it.

Caveats: at high gain the troughs hit a numerical floor (10⁻¹²) that keeps severity positive, so their depth is an artefact (the onset and the band don't depend on it). The band edges come from a finite search and could reach lower. We make no claim about later bifurcations under noise, and no attempt to measure a Feigenbaum constant. The hump shape itself is an assumption, not a measurement.

## Reproduce

```bash
pip install -r requirements.txt
cd src
python kappa_regimes.py
python startpoint.py
python phase_diagram.py
python bifurcation.py
```

Full derivations are in [`paper/model.pdf`](https://github.com/tevops/agent-context-drift/blob/main/paper/model.pdf).

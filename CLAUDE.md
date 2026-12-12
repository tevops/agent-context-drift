# Handoff: agent-context-drift

You are continuing a research-notebook project that began as a chat. Read this first.

## What this is
An illustrative stochastic model of context drift in agent loops (user's word: 'illustrative', never 'toy'). FIFO window length L; each step appends X_t ~ P(. | W_t) and evicts the oldest item. "Good" = window letters (as integers) are contiguous. P is a pattern-completion function: the worse the window, the lower the chance of a good draw. Severity is an EXTERNAL diagnostic the model never sees.

## Established so far
- Metric I, κ = (max-min)-(|W|-1), unbounded: birth-death chain, recovery p(κ). Stationary distribution exists iff sum_k prod_{j<=k} (1-p(j))/p(j) < inf. Threshold is p_min vs 1/2 (p_min = lim p(κ)). p(0)=0.95 alone does not decide the fate.
- Metric II, b = number of gaps > 1, bounded in 0..L-1: finite chain, always recurrent; question is where mass concentrates. Net step per FIFO update is in {-2..+2}.
- HARM IS SHARE-BASED (decided 2026-12-12, user: '1 bad instruction in 100 vs 1 in 2'): q(b) = q0 * (q_min/q0)^(b/(L-1)) (model.q_share). The old count-based q0*decay^b made 'longer windows end up more broken', an artefact of that assumption; dropped. Label share-based as an ASSUMPTION: Gao et al. 2026 support share (front-loaded drop); Chroma and many-shot jailbreaking (Anil 2024) suggest count matters too.
- Phase diagram over (q_min, L): the worst case decides, L matters only a little. Tipping point (half broken) exact via model.tipping_point: 0.050/0.107/0.144/0.185/0.206/0.227 for L=2/3/4/6/8/12 -> limit 1/(4 q0) = 0.263. Start point is irrelevant (ergodic).
- Simulation numbers to reproduce: kappa_regimes.py -> mean kappa ~0.08 vs ~8100 at T=20000; startpoint.py (q_min=0.2) tail means 3.09 vs 2.97; Sec. 5 table q_min 0.5/0.1 -> 0.76/0.580/0.001 and 5.82/0.012/0.384. All pinned in tests/test_model.py.

## Decisions the user made (do not relitigate)
- Severity is a diagnostic, not something the model observes. Do NOT add a hidden-state/observation-noise layer.
- Pushback is a fine-tuning artifact; set aside for now. Tool-call grounding is also set aside. Keep recovery, pushback, grounding as three separate operators if reintroduced.
- Output goal: a Medium post and a GitHub repo, ideally hosted on GitHub Pages (docs/index.md).
- Name (2026-12-12): "context drift" everywhere (repo tevops/agent-context-drift). Keep "context rot" ONLY where citing the term (Chroma 2025), so searches for it still find the work.
- User wants the COMPLETE LaTeX re-exported whenever the model changes (paper/model.tex), not diffs.
- p(0) = q0 = 0.95 is based on BullshitBench v2 (best frontier models ~90-95% clear pushback, checked 2026-12-12). Cited in docs, paper Sec. 2 and kappa_regimes.py as a PROXY: the benchmark measures single-prompt pushback, not in-loop recovery; keep that caveat.
- Site examples use COUNTING NUMBERS (e.g. `3 4 5 9`), never letters: letters clashed with the variable name b. The κ-vs-b comparison table on the site is pinned by tests/test_model.py::test_site_comparison_table.
- NO ANALOGY BOXES (2026-12-12): the user called the whiteboard boxes 'slop'; all removed. Explain terms in plain words where defined.
- NO PHYSICS ENVY: the overcorrection/Ricker-hump bifurcation (g = L+1, hysteresis widths) was dropped from the write-up because its axes (gain g, severity) are unmeasurable. Replaced by src/fault_sweep.py: inject outside faults at rate x, sweep up then down, plot the agent's own error rate. Loop (hysteresis) only for an S-shaped response (tolerance then collapse) AND a long window (L=120: tips 24%, recovers 18%); the smooth slide gives none. src/bifurcation.py and paper Sec. 11 are legacy until the paper re-export.
- STOPPING (src/stop_rules.py): runs stop after writing enough items of a stop set (15 primes, 5 powers of two, 5 multiples of 10, reach 50, reach 50 + last 3 in order); skips count (the LLM can't tell). Finding: the stop rule sets run length (0.6x to 5x, powers of two 41% never stop at q_min 0.05) but not how often a stop is on a clean window (set by q_min).
- REVIEW FLOW: the write-up is drafted in a Claude doc (https://claude.ai/artifact/QrogbaBJmfKpfAKR7JcCSb), reviewed via comments, THEN ported to docs/index.md and the paper. The doc is the source of truth for wording; the user also writes there in their own voice (the intro is theirs).
- Licence: none for now (all rights reserved). Credit as GitHub handle "tevops" only, no real name (CITATION.cff).
- Real repo is ~/Desktop/agent-context-drift; ~/Desktop/agent-context-rot is the stale original (its .venv is still used for local Python).

## Honest positioning (keep in any write-up)
Compounding error is old (imitation learning). Markov language around hallucination exists: Wu et al. 2024 (arXiv 2410.20340) is an absorbing-chain DECODING method, not an error-dynamics model; closest neighbours are Singh & Pawar 2026 (arXiv 2608.14588) and Jamshidi et al. 2026 (arXiv 2606.07937), both on propagation between agents. CLOSEST EMPIRICAL WORK: Sinha et al. 2025 (arXiv 2509.09677, ICLR 2026) measured 'self-conditioning' = models err more when context holds their own errors; this IS our momentum assumption. User wants WELL-CITED sources (Mittal 2026 rejected as a one-author paper). Use Kwa et al. (METR, NeurIPS 2025, arXiv 2503.14499; success falls with task length, ~7-month doubling) and Laban et al. (ICLR 2026 oral, arXiv 2505.06120; 39% multi-turn drop, rarely recover after a wrong turn). Also cited: Reliability Science Framework 2026 (arXiv 2603.29231; faster-than-linear decay), METR Nov 2026 update (doubling ~3.6 months). Numbers came from search summaries 2026-12-12; verify against the papers before Medium. Possibly less covered: bounded-vs-unbounded metric comparison, the share-based (q_min, L) phase diagram, the fault-injection hysteresis test with measurable axes, the three-operator split. Needs empirical grounding to be a contribution. Citations in docs/index.md were checked on 2026-12-12 (links included).

## Next steps (in rough priority)
1. Port the reviewed Claude doc to docs/index.md and re-export the COMPLETE paper (replace Sec. 11 bifurcation with the fault sweep, add stop rules, share-based Sec. 5-6). Then decide whether to delete src/bifurcation.py and the hump code.
   Open ideas: a stop token whose chance rises with mess (premature 'done'); read the shape of Sinha et al.'s accuracy-vs-planted-error curve (S-shaped -> hysteresis possible).
2. Empirical grounding: replace synthetic κ/b with a measured degradation score on real agent transcripts; fit p(κ).
3. Publishing: DONE username (tevops) and MathJax (docs/_includes/head-custom.html). TODO: enable Pages (Settings -> Pages -> main /docs), confirm math renders live, then adapt for Medium (Medium has no LaTeX: export equations as images).

## Notes
- Local Python: uv-managed .venv at repo root (no Xcode/sudo on this Mac). Run `../.venv/bin/python <script>` from src/; type-check with `.venv/bin/pyright --pythonpath .venv/bin/python` from the root. Figures write to figures/ (absolute paths via model.FIGURES); CI (.github/workflows/build.yml) also copies them to docs/figures.
- paper/model.tex references ../figures/*.png; compile from paper/ with pdflatex twice.
- The paper still has the old count-based Sec. 5 table and Sec. 11 bifurcation until the re-export.

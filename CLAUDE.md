# Handoff: agent-context-drift

You are continuing a research-notebook project that began as a chat. Read this first.

## What this is
An illustrative stochastic model of context drift in agent loops (user's word: 'illustrative', never 'toy'). FIFO window length L; each step appends X_t ~ P(. | W_t) and evicts the oldest item. "Good" = window letters (as integers) are contiguous. P is a pattern-completion function: the worse the window, the lower the chance of a good draw. Severity is an EXTERNAL diagnostic the model never sees.

## Established so far
- Metric I, κ = (max-min)-(|W|-1), unbounded: birth-death chain, recovery p(κ). Stationary distribution exists iff sum_k prod_{j<=k} (1-p(j))/p(j) < inf. Threshold is p_min vs 1/2 (p_min = lim p(κ)). p(0)=0.95 alone does not decide the fate.
- Metric II, b = number of gaps > 1, bounded in 0..L-1: finite chain, always recurrent; question is where mass concentrates. Net step per FIFO update is in {-2..+2}.
- Phase diagram over (decay of q(b)=q0*decay^b, L) shows a boundary that moves toward slower decay as L grows. Start point is irrelevant (ergodic).
- Simulation numbers to reproduce: kappa_regimes.py -> self-correcting mean kappa ~0.08, runaway reaches ~8100 at T=20000; startpoint.py tail means ~3.09 vs ~2.92.

## Decisions the user made (do not relitigate)
- Severity is a diagnostic, not something the model observes. Do NOT add a hidden-state/observation-noise layer.
- Pushback is a fine-tuning artifact; set aside for now. Tool-call grounding is also set aside. Keep recovery, pushback, grounding as three separate operators if reintroduced.
- Output goal: a Medium post and a GitHub repo, ideally hosted on GitHub Pages (docs/index.md).
- Name (2026-12-12): "context drift" everywhere (repo tevops/agent-context-drift). Keep "context rot" ONLY where citing the term (Chroma 2025), so searches for it still find the work.
- User wants the COMPLETE LaTeX re-exported whenever the model changes (paper/model.tex), not diffs.
- p(0) = q0 = 0.95 is based on BullshitBench v2 (best frontier models ~90-95% clear pushback, checked 2026-12-12). Cited in docs, paper Sec. 2 and kappa_regimes.py as a PROXY: the benchmark measures single-prompt pushback, not in-loop recovery; keep that caveat.
- Site examples use COUNTING NUMBERS (e.g. `3 4 5 9`), never letters: letters clashed with the variable name b. The κ-vs-b comparison table on the site is pinned by tests/test_model.py::test_site_comparison_table.
- Site 💡 drop-downs tell ONE story: the whiteboard of sticky notes (= the model). Don't add boxes with new analogy worlds (user rejected a mix of 9 worlds). Worked examples are fine.
- Licence: none for now (all rights reserved). Credit as GitHub handle "tevops" only, no real name (CITATION.cff).
- Real repo is ~/Desktop/agent-context-drift; ~/Desktop/agent-context-rot is the stale original (its .venv is still used for local Python).

## Honest positioning (keep in any write-up)
Compounding error is old (imitation learning). Markov language around hallucination exists: Wu et al. 2024 (arXiv 2410.20340) is an absorbing-chain DECODING method, not an error-dynamics model; closest neighbours are Singh & Pawar 2026 (arXiv 2608.14588) and Jamshidi et al. 2026 (arXiv 2606.07937), both on propagation between agents. CLOSEST EMPIRICAL WORK: Sinha et al. 2025 (arXiv 2509.09677, ICLR 2026) measured 'self-conditioning' = models err more when context holds their own errors; this IS our momentum assumption. Intro cites 2026 evidence (user wants AS RECENT AS POSSIBLE): Mittal 2026 'How Fast Do Agents Rot?' (arXiv 2609.01660; fixed per-step reliability -> geometric decay; we predict faster-than-geometric), Reliability Science Framework 2026 (arXiv 2603.29231; faster-than-linear decay), METR Nov 2026 update (doubling ~3.6 months). Numbers came from search summaries 2026-12-12; verify against the papers before Medium. Possibly less covered: bounded-vs-unbounded metric comparison, the (decay, L) phase boundary, the three-operator split. Needs empirical grounding to be a contribution. Citations in docs/index.md were checked on 2026-12-12 (links included).

## Next steps (in rough priority)
1. Bifurcation extension: DONE and run 2026-12-12 (src/bifurcation.py, paper Sec. 11, docs). Ricker hump on window mean; proved stable iff g < L+1 (numerically confirmed). Finding: L>=2 onset is abrupt with hysteresis; large oscillation coexists below L+1, band widens with L (edge ~0.66(L+1) at L=8); noise triggers it early. Troughs hit the 1e-12 floor at high g (artefact; onset and band are floor-independent).
2. Empirical grounding: replace synthetic κ/b with a measured degradation score on real agent transcripts; fit p(κ).
3. Publishing: DONE username (tevops) and MathJax (docs/_includes/head-custom.html). TODO: enable Pages (Settings -> Pages -> main /docs), confirm math renders live, then adapt for Medium (Medium has no LaTeX: export equations as images).

## Notes
- Local Python: uv-managed .venv at repo root (no Xcode/sudo on this Mac). Run `../.venv/bin/python <script>` from src/; type-check with `.venv/bin/pyright --pythonpath .venv/bin/python` from the root. Figures write to figures/ (absolute paths via model.FIGURES); CI (.github/workflows/build.yml) also copies them to docs/figures.
- paper/model.tex references ../figures/*.png; compile from paper/ with pdflatex twice.
- The paper's Sec. 5 table (mild 0.85 vs steep 0.55 decay) was corrected 2026-12-12 to what the code gives (L=8, T=30000, seeds 1 and 2: 1.87/0.380/0.015 and 6.89/0.001/0.898); the older chat values were not reproducible.

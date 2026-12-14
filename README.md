# agent-context-drift

An illustrative Markov-chain model of context drift (often called "context rot") in LLM agent loops: a FIFO window of length L, a pattern-completion process whose odds of a good draw fall as the window gets worse, and two severity metrics (unbounded span-based κ, bounded break-count b).

**📖 Read the write-up: [tevops.github.io/agent-context-drift](https://tevops.github.io/agent-context-drift/)**

Full math and proofs: [`paper/model.pdf`](paper/model.pdf). The site's source is [`docs/index.md`](docs/index.md).

## Layout

| Path | What |
|---|---|
| `src/model.py` | FIFO process, κ and b metrics, simulators |
| `src/kappa_regimes.py` | Metric I: self-correcting vs runaway (p_min vs ½) |
| `src/phase_diagram.py` | Phase diagram over (worst-case odds q_min, L) |
| `src/startpoint.py` | Ergodicity check from two extreme starts |
| `src/fault_sweep.py` | Fault-injection sweep: when an agent can get stuck broken (hysteresis) |
| `src/stop_rules.py` | Finite tasks: how the stop rule sets run length |
| `.github/workflows/build.yml` | Runs all of the above on GitHub and commits the outputs |
| `paper/model.tex` | Full LaTeX derivation (`pdflatex model.tex`, run twice) |
| `tests/` | Regression tests for the metrics, invariants and quoted numbers |
| `figures/`, `data/` | Generated outputs |
| `CLAUDE.md` | Handoff notes for continuing in Claude Code |

## Run

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest                      # checks every number quoted in the write-up
pyright                     # type check
cd src && python kappa_regimes.py && python startpoint.py && python phase_diagram.py && python fault_sweep.py && python stop_rules.py
```

No local Python? Pushing to `main` runs all of the above on GitHub Actions, which also recompiles `paper/model.pdf` and commits the regenerated figures.

## Status

Illustrative model, no empirical calibration. See the "What the model leaves out" and "Related work, and what may be new" sections of the write-up before citing it as a contribution.

## License

No licence has been chosen yet, so all rights are reserved: you are welcome to read and run the code, but please ask before reusing it.

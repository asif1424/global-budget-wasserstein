# Global-Budget Wasserstein Ambiguity for Multi-Period Mean–CVaR Portfolio Choice

Code accompanying the paper

> **A. Rahaman (2026).** *Global-Budget Wasserstein Ambiguity for Multi-Period Mean–CVaR Portfolio Choice: Exact Linear Programs and Calibrated Budgets.*

A single Python program, `global_budget_wasserstein.py`, runs the 15 unit tests
of Appendix A and reproduces every table and figure of the paper: the
non-rectangularity example, the Monte Carlo study in six environments, the
long-horizon certified dynamic program and the real-data backtest on the ten
Ken French industry portfolios.

## Quick start

```bash
git clone https://github.com/asif1424/global-budget-wasserstein.git
cd global-budget-wasserstein
pip install -r requirements.txt
python global_budget_wasserstein.py
```

The run reported in the paper (`RWDP_MODE=quick`, the default) takes about
**56 minutes** on 2 CPU cores: about 1 minute for the unit tests, 47 minutes for
the Monte Carlo study, 9 minutes for the long-horizon study, plus the real-data
backtest. Figures are written to `figures/` and tables are printed to the
console; the console output of the verified run is in
[`expected_output.txt`](expected_output.txt).

## Data

The real-data backtest (Section 9) uses the daily value-weighted returns of the
**10 Industry Portfolios** from the
[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
The program downloads the file automatically. If the download fails, download
`10_Industry_Portfolios_daily_CSV.zip` yourself and either put it in the
repository folder (or in `data/`) or point to it:

```bash
RWDP_FILE=/path/to/10_Industry_Portfolios_daily_CSV.zip python global_budget_wasserstein.py
```

The sample ends on **30 September 2026**, as in the paper, so newer versions of
the file give the same results (set `RWDP_END` to change the end date). All
other results are obtained by simulation and need no data.

## What the program reproduces

| Step | Content | Paper |
|---|---|---|
| 1 | 15 unit tests, each against an independent computation | Appendix A, Table 15 |
| 2 | Non-rectangularity example: worst case 2/19 vs 1/5 | Theorem 1, Proposition 1, **Figure 1** |
| 3 | Monte Carlo study, environments E1–E6, n ∈ {250, 1000, 4000} | Section 7, Table 1 |
| 4 | Robust value and budget multiplier on the E3 kernel | Section 7.2, **Figure 2** |
| 5 | Regret under the true law | **Table 3**, **Figure 3** |
| 6 | Regret under worst-case global and rectangular shifts | **Tables 4–5**, **Figure 4** |
| 7 | Global vs rectangular: paired tests with Holm correction | **Table 6**, **Figure 5** |
| 8 | Coverage, certificate validity, relative slack, plug-in optimism, ablation | **Tables 7–10** |
| 9 | Long horizons with the certified dynamic program | **Table 11**, **Figure 6** |
| 10 | Real-data backtest: validation, test, bootstrap intervals | **Tables 12–14**, **Figure 7** |

The console labels follow the program's internal names. Table 17 of the paper
gives the correspondence; in short:

| Paper | Program |
|---|---|
| Theorem 1, Proposition 1 | Thm A, Prop A′ |
| Theorem 2 | Thm B |
| Theorem 3 | Thm D |
| Proposition 2 | Prop E |
| Theorem 4 | Thm B′ |
| Lemma 1, Theorem 5 | Thm C |
| GB-DTV(m=1) | GB-v4(m=1.0) |
| Table 3 / 4 / 5 / 6 / 7–10 / 11 | TABLE 1 / 2a / 2b / 3 / 4 / 5 |

## Configurations

| | `RWDP_MODE=quick` (paper, Table 16) | `RWDP_MODE=full` (Section 10) |
|---|---|---|
| Monte Carlo replications per cell | 4 | 30 |
| Long horizon | T ∈ {3, 6}, G = 11, 2 samples, 20,000 paths | T ∈ {3, 6, 12}, G = 21, 4 samples, 50,000 paths |
| Real data | start 2010-01-01, refit every 126 days | start 2000-01-01, refit every 63 days |

Other environment variables: `RWDP_FILE` (path to the data file), `RWDP_END`
(last date of the real-data sample, default 2026-09-30), `RWDP_SOURCE`
(`auto`, `french10` or `yahoo`) and `FIG_DIR` (figure folder, default
`figures`; set it to an empty string to show figures interactively).

## Reproducibility

- All seeds are fixed: the Monte Carlo seeds are derived from (environment,
  n, replication), the long-horizon seeds from (T, replication) and the
  real-data bootstrap seeds from the refit date.
- All linear programs are solved with HiGHS through `scipy.optimize.linprog`.
  **Use SciPy 1.16.3** (pinned in `requirements.txt`). Other HiGHS versions can
  return a different optimal vertex of a degenerate LP; with SciPy 1.17 and
  1.18, for example, the GB(boot) regret in E2 at n = 4000 becomes 0.184
  instead of 0.192. All other cells we checked are unaffected.
- Verified with Python 3.13, NumPy 2.3.5, SciPy 1.16.3, pandas 3.1,
  scikit-learn 1.9 and Matplotlib 3.11. Every number in Tables 3–11 (including
  all 594 cells of Tables 3–5) matches the paper; only the run times in
  Table 11 depend on the machine.

## Repository contents

| File | Description |
|---|---|
| `global_budget_wasserstein.py` | The program |
| `expected_output.txt` | Console output of the verified run (Steps 1–9; the real-data output will be added) |
| `figures/` | Figures 1–6 of the paper, as produced by the program (Figure 7 will be added with the real-data run) |
| `requirements.txt` | Python dependencies (SciPy pinned) |
| `CITATION.cff` | Citation metadata |
| `LICENSE` | MIT licence |

## Citation

```bibtex
@article{rahaman2026globalbudget,
  author = {Rahaman, Asifur},
  title  = {Global-Budget Wasserstein Ambiguity for Multi-Period Mean--CVaR Portfolio Choice: Exact Linear Programs and Calibrated Budgets},
  year   = {2026}
}
```

## Licence

MIT — see [`LICENSE`](LICENSE).

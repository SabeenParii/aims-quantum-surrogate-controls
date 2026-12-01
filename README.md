# Parameter-matched classical controls for a time-only hybrid quantum surrogate

This repository holds the protocol, the dated amendment, the code and all results of the study
"Does the quantum feature map help? Parameter-matched classical controls for a time-only hybrid quantum
surrogate of a breast cancer cardiotoxicity model". All data are simulated; no patient data are used.

## Order of events

The commit history shows when each part was fixed.

| Commit | Content |
|---|---|
| 1524752 | Protocol and models, before any run |
| 8307b3c | Experiment code as run |
| 2ec4571 | Prespecified analysis results (480 runs) |
| 77c1408 | Descriptive figures |
| fe82975 | Amendment 1 (exact source circuit QF, QF0), before its runs |
| 4679243 | Amendment 1 code, gradients checked |
| 1300963 | Amendment 1 analysis code, before results |
| later | Holm-consistent verdicts, post hoc checks and supplementary file |

SHA-256 checksums:

- `protocol.txt`: `0718dcc5d6c880c181f094b7391e9ae3a9b3f02f51122436f72427120889e024`
- `protocol_amendment1.txt`: `15a75b3accf464659934dd20e2a44d7a7411c2c1791955fea11c9103e414f403`

## Files

| Path | Content |
|---|---|
| `protocol.txt`, `protocol_amendment1.txt` | Analysis plan and amendment |
| `hqnn.py`, `fastq.py`, `fastqf.py`, `experiment.py` | Models, state-vector simulation and training |
| `runs/` | Data (`data.npz`) and one JSON file per prespecified run |
| `analysis.py`, `analysis_amend1.py`, `verdict_holm.py` | Prespecified analysis; `results/`, `results_amend1/` |
| `exp_extra.py`, `analysis_extra.py`, `runs_extra/` | Post hoc: linear layer L and second initial state |
| `exp_review2.py`, `analysis_review2*.py`, `runs_review2/` | Post hoc: learning rate, linear output, fixed-frequency layer TRF, scoring against the deterministic trajectory |
| `analysis_review3.py` | Post hoc: exact sign-flip test and detectable differences |
| `spectrum.py` | Frequency spectrum of the circuits |
| `figures.py`, `figures/` | Figures of the manuscript |
| `make_supp.py`, `make_tab_posthoc.py`, `supplementary/` | Supplementary file and post hoc table |
| `claim_check.py`, `claim_table.csv` | Every numerical claim of the manuscript checked against the result files |
| `log*.txt` | Run logs |

## Reproducing

Python 3 with numpy, pandas and matplotlib. Runs are CPU only.

```
python experiment.py 0 1            # prespecified runs (part 0 of 1)
python experiment.py 0 1 amend1     # amendment runs
python analysis.py
python verdict_holm.py
python analysis_amend1.py
python figures.py
python make_supp.py
python claim_check.py     # prints ALL HOLD when every claim matches
```

## License

MIT.

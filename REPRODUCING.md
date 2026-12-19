# Reproducing the TNC-Synth checks

## Inputs

The offline demo needs no external files. For the archived comparison run `python3 -B reproduce.py /path/to/tnc-synth`. Keep that directory separate from the checkout. The command reads the following files using the SHA-256 values in [analysis/inputs.py](analysis/inputs.py).

| Location in the original project | Files |
| --- | --- |
| `dataset/predictor_split/` | `train.jsonl` |
| `dataset/` | `synthesis_holdout_h2.jsonl` |
| `results/residual_gru/` | `metrics.json`, `model.pt` |
| Round 3 runs | `frozen-plan.json`, `measurements.jsonl` |
| Round 7 programs | `TNC-R7-Step2.zip`, `TNC-R7-Step5.zip` |
| Round 7 runs | `TNC-R7-stress.json`, `TNC-R7-confirm.json` |

For rounds 3 and 7 the reader checks the archive root and the experiment subdirectories. Numbered duplicates are accepted only when their bytes match. No archived Python code is imported or executed. The ZIP reader uses the stored logistic model and catalog. The checkpoint reader reads thirteen fixed float arrays from the identified model and ignores pickled objects.

## Calculations

1. **Familiar workflows.** Reconstruct the training frequencies, token mapping and full-prefix table. Score each distinct state using the residual GRU and stored validation threshold. Check the greedy selector against the exact oracle at the observed states. The aggregate target covers 6,434 requirements across 4,773 states from 1,000 held-out executions. Frequency yields 1,694 excess assignments and the gated model yields 1,214, a 28.34% reduction. Both have zero omissions. The prefix table selects the same sets as the gated model. Floating-point details can vary between Python and PyTorch. The comparison checks selections and counts.
2. **Unseen routes.** Pair the frozen decisions with the measured requests. For each history, keep the original set size and count how many requests the most frequent next destinations could cover in hindsight. There are 27 observed immediate omissions and a lower bound of 20 at those sizes over 15 routes. This is a retrospective bound.
3. **Dispatch.** Verify every recorded selection against the controller using the authorized current operation and past observations. For each load, the 24 scripts give 1,244 excess assignments with All and 276 with Logit3, a 77.81% reduction. Exact1 needs 205 pre-dispatch changes and Logit3 needs 151. All 192 sessions complete across the four policies and two loads.
4. **Withdrawal.** Use the last successful background connection completion after each sensitive operation. Match by load, script, client and operation position. The nearest-rank p50 uses the 32nd order statistic of 64 measurements in each condition. The serial comparison is 456.142 to 155.644 ms and the four-client comparison is 656.874 to 206.515 ms. The reductions of 65.9% and 68.6% use the ratio of these quantiles. The paired run contains 96 sessions, 1,128 calls and 128 matched pairs.

These checks cover selected findings. They do not remeasure Kubernetes, train a new model, replay the Alibaba traces, repeat every sensitivity study or establish the provenance of the recorded events. A fresh measurement should be analyzed separately from the fixed archive.

## Training

The optional CPU training scripts use NumPy and scikit-learn, with PyTorch for the residual GRU. The optional [dependency list](requirements-train.txt) is separate from the standard-library checks. It is not a lockfile for the original lab environment.

Use three disjoint, labeled JSONL splits. Each row contains `execution_id`, `task_id`, `current_step`, `trajectory` (an ordered array of tokens), `candidate_capability` and binary `future_label`. Keep final holdouts out of fitting and validation. Run from the repository root with a fresh output directory for each run.

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-train.txt
python3 app/tnc_baseline_predictor.py --train "$SPLITS/train.jsonl" --val "$SPLITS/validation.jsonl" --test "$SPLITS/test.jsonl" --out results/frequency
python3 app/tnc_residual_gru_predictor.py --train "$SPLITS/train.jsonl" --val "$SPLITS/validation.jsonl" --test "$SPLITS/test.jsonl" --out results/residual
```

Set `SPLITS` to your split directory before running the commands. The original seed-42 training script is included with one change to request weights-only checkpoint loading. The new outputs do not replace the pinned artifacts used by the archived comparison.

## Scope of the code

The five-service baseline, selector and compiler retain their study implementations. The offline store modules use package-relative imports and a local precondition helper. The guard stops after producing a JSON Patch with six tests and a single removal. The cluster write path is omitted. The replay driver, independent Python forward pass, demo and unit tests were prepared for this repository after the experiments.

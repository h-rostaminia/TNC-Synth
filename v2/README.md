# TNC-Synth 2.0.0

[![Software DOI 10.5281/zenodo.25874839](https://zenodo.org/badge/DOI/10.5281/zenodo.25874839.svg)](https://doi.org/10.5281/zenodo.25874839)

**Least-Privilege Service Access for Workflows Under Policy Update Budgets**

Hassan Rostaminia · [ORCID 0009-0006-6956-3890](https://orcid.org/0009-0006-6956-3890)

TNC-Synth selects a service set at each dispatch. A trusted dispatcher supplies the current authorized request. The controller may narrow an independent reference set if it can still pay for any repair before that reference changes. This package implements the mathematical model and replays local inputs. It does not configure a cluster or send service requests.

## Quick check

Extract the archive. From the directory containing run.py, run the following in a terminal with Python 3.10 or later. These two commands use only the standard library. The standalone release was tested with CPython 3.12.

    python3 -B -m unittest -v
    python3 -B run.py --output verification.json

The tests cover 51 local tables and a synthetic stream of 100 workflows with 103 calls. Expect a maximum of five probes and a longest first hit of three. The two computations use the same reference model. A separate breadth-first search reconstructs request prefixes. The output lists the empirical data actually processed. With no data flags that list is empty. Choose a new output name for each run.

## Reproduce the empirical comparisons

See [DATA.md](DATA.md) for the exact inputs, sources, processing and checksums. The program performs no downloads. No credentials or shell commands are needed by the controller.

* For the task sample, install the optional reader in an isolated environment, then run all 19 comparisons. The sample must be the pinned Parquet file.
* For the microservice samples, place both compressed files in one directory and use the raw mode. Users who have the two pinned derived JSONL files may use the derived mode instead. Never mix original and derived inputs in the same flag.

    python3 -m pip install -r requirements-atlas.txt
    python3 -B run.py --atlas /path/to/MCP-Atlas.parquet --output atlas.json
    python3 -B run.py --raw /path/to/sample-data --output traces.json
    python3 -B run.py --traces /path/to/derived --output derived.json

The task flag can be combined with either trace flag. The program rejects a digest mismatch and fails if any verified aggregate differs. Only use data you are entitled to access. The optional package installation requires access to a package source. Evaluation runs locally.

## Reading the results

N counts logical set changes, including the first installation of each workflow and excluding terminal resets. U counts assignments unused by the current and immediately following call. At the final call, all optional labels count. Each row reports N / U. The primary projection uses service prefixes. Exact names keep the same folds and initial class.

| Input | Strict | StrictRunFull | Dual | RunFull |
| --- | ---: | ---: | ---: | ---: |
| Prefixes | 1257 / 85 | 1257 / 85 | 1258 / 74 | 1258 / 74 |
| Reverse order | 1257 / 85 | 1257 / 85 | 1258 / 75 | 1258 / 75 |
| Exact tools | 1813 / 469 | 1813 / 469 | 1813 / 464 | 1813 / 465 |
| 2021 sample | 1079 / 465 | 1079 / 465 | 1079 / 438 | 1079 / 442 |
| 2022 sample | 2859 / 1104 | 2859 / 1104 | 2864 / 1041 | 2861 / 1077 |

Strict uses a local floor. Dual uses a local ceiling. Both use a global floor with one extra update per hundred reference changes. A Full variant reserves for the entire reference. DualEarly chooses the smallest feasible set. PlanHold is the reference, and Current always installs the requested singleton without enforcing the update limits.

The primary eleven-assignment reduction comes from local rounding. Dual and RunFull agree on every primary call. The trace comparisons report changes in logical selections only. They do not measure exposure time, failures or security incidents.

## Review map

| File | Purpose |
| --- | --- |
| controller.py | Fitted reference, reference transitions, recursive core and exact conditional ranking |
| reserve.py | Five-probe bound, last-credit reduction, local enumeration and value comparisons |
| replay.py | Counters, guards, independent prefix reconstruction and grouped partitions |
| inputs.py and extract.py | Pinned input readers, validation and trace extraction |
| run.py and test_release.py | Command-line checks and regression tests |
| expected.json | Reference counters used only after decisions have been computed |
| evidence/ | Original task-sample console summaries with local paths omitted, plus aggregate trace results |

Early experiments used numbered project scripts. This standalone package implements the final comparison in a single directory. The supplied task summaries record those earlier runs. Re-running the standalone reader on the exact sample is the end-to-end data check. Workflow identifiers and raw records are excluded.

## Citation and license

Hassan Rostaminia. *TNC-Synth: Least-Privilege Service Access for Workflows Under Policy Update Budgets*, version 2.0.0. Zenodo. [10.5281/zenodo.25874839](https://doi.org/10.5281/zenodo.25874839). See [CITATION.cff](CITATION.cff). The prior [v1.0.0 release](https://github.com/h-rostaminia/TNC-Synth/tree/v1.0.0) is a separate implementation. Its archival identifier belongs to that version.

The code is licensed under the [MIT License](LICENSE). Data remain subject to their source terms.

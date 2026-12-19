# TNC-Synth

[![Offline checks](https://github.com/h-rostaminia/TNC-Synth/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/h-rostaminia/TNC-Synth/actions/workflows/checks.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25431846.svg)](https://doi.org/10.5281/zenodo.25431846)

**Trajectory-Conditioned Network Capability Synthesis for Agent Workflows**

Hassan Rostaminia · [ORCID](https://orcid.org/0009-0006-6956-3890)

TNC-Synth selects a subset of the services an agent is already authorized to reach. It uses workflow history to estimate near-term demand and compiles the chosen set into a Cilium network policy.

This repository contains two controllers. The first uses a frequency prior and a gated residual GRU to predict service demand. The second receives the current destination from a trusted dispatcher. It uses prediction only to rank additional read services. Its guarded withdrawal builds a conditional JSON Patch for removing an individual sensitive grant.

## Run the offline example

Use Python 3.10 or later from the repository root. The demo, tests and result checks use only the standard library. They make no network requests and apply no policies.

```bash
python3 -B demo.py
python3 -B -m unittest discover -v
```

The example first compiles two small reporting policies using illustrative scores. It then regenerates 24 shopping scripts and compares the three policies that require no model or recorded observations. Assuming each scripted call succeeds, the expected counts are

| Policy | Scored decisions | Excess assignments | Required assignments retained | Pre-dispatch changes |
| --- | ---: | ---: | ---: | ---: |
| All | 234 | 1,244 | 394 | 0 |
| Exact1 | 234 | 0 | 234 | 205 |
| Fixed3 | 234 | 281 | 283 | 156 |

The first two calls of each script provide context. Scoring uses the current and next service, with a shorter horizon at the end of the script. Later withdrawals are counted separately from pre-dispatch changes. This simulation makes no timing or availability measurements.

The tests cover all 32 binary demand sets in the five-service example, all 512 subsets of the nine-service policy catalog, the read-set selection rules, and preconditions for sensitive grant removal.

## Check the limits of greedy selection

Run the 11 dependency scenarios in a fresh checkout. The command writes a summary and a detailed report under `results/synthesis_dependency_v3/`.

```bash
python3 -B synthesis/tnc_synthesizer_v3.py
```

For each scenario the exact solver evaluates all 32 capability sets. The greedy selector matches the exact solution in 10 of 11 scenarios. In `non_nested_local_optimum`, its objective is 1.6339% above the minimum. No remaining service can be removed individually while preserving coverage. Reaching the optimum requires restoring the export service and removing the database and report services. This example shows why single-removal minimality does not guarantee global optimality.

## Check archived results

If you already have the external study files, point the following command at the original project directory. Keep it outside this checkout.

```bash
python3 -B reproduce.py /path/to/tnc-synth
```

The program verifies ten input files by SHA-256, runs an independent forward pass on the seed-42 checkpoint, replays both store experiments and checks selected results in the manuscript. It prints only aggregate results. See [the reproduction notes](REPRODUCING.md) for all input names, calculations and limits.

The repository excludes the original run records, trained weights and raw traces. The demo, dependency scenarios and unit tests are self-contained. Verifying the reported reductions for the learned controllers and the withdrawal timings requires the ten archived inputs. No cluster access or credentials are needed for any offline check.

## Code map

| Path | Purpose |
| --- | --- |
| [app](app/) | Frequency baseline and residual GRU training scripts |
| [synthesis](synthesis/) | Greedy selector, exact oracle and five-service policy compiler |
| [store](store/) | Shopping schedule, read ranking, policy checks and conditional patch construction |
| [analysis](analysis/) | Independent numerical checks on the archived inputs |
| [tests](tests/) | Offline examples and regression checks |

For optional training, see [Training](REPRODUCING.md#training). The live Kubernetes deployment, application images and packet collection tools are outside this repository. Policies generated here describe the study topology and assume separate application authorization.

## Citation

Hassan Rostaminia. *TNC-Synth: Trajectory-Conditioned Network Capability Synthesis for Agent Workflows*. Research manuscript, 2026.

## Acknowledgments

ChatGPT (OpenAI) assisted with supplementary test and offline analysis code.

## Third-Party Notices

See [NOTICE.md](https://github.com/h-rostaminia/TNC-Synth/blob/main/NOTICE.md) for third-party attribution and licensing information.

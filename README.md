# TNC-Synth

[![Software DOI 10.5281/zenodo.25874839](https://zenodo.org/badge/DOI/10.5281/zenodo.25874839.svg)](https://doi.org/10.5281/zenodo.25874839)

**Least-Privilege Service Access for Workflows Under Policy Update Budgets**

[Hassan Rostaminia](https://orcid.org/0009-0006-6956-3890) · [Software citation](CITATION.cff) · [Version 2 implementation](v2/) · [Data sources](v2/DATA.md)

TNC-Synth studies how a workflow dispatcher can narrow a service grant when it cannot afford to replace the policy on every call. The dispatcher supplies the current authorized destination. The controller tests whether it can still cover every legal continuation within both a global and a class-specific update budget.

## Choose a version

| Version | Research question | Code and documentation |
| --- | --- | --- |
| 2.0.0 | Which services may be removed while keeping enough capacity for a later repair? | [Implementation and reproduction guide](v2/README.md) |
| 1.0.0 | How can workflow history guide destination selection and withdrawal? | [Tagged source](https://github.com/h-rostaminia/TNC-Synth/tree/v1.0.0) · [Original documentation](https://github.com/h-rostaminia/TNC-Synth/blob/e2780fb764a4c6d8b69c57df10c0f7777070e520/README.md) |

## Run version 2

From the repository root, use Python 3.10 or later. These checks use the standard library and make no network requests.

    cd v2
    python3 -B -m unittest -v
    python3 -B run.py

The default run checks 51 local cases and a synthetic example with 100 workflows and 103 calls. The largest number of hypothetical reference transitions is five. The default run does not read empirical inputs or modify live policies.

For a workload replay, obtain the exact inputs described in [the data notice](v2/DATA.md). Follow the [reproduction guide](v2/README.md) for all 19 MCP-Atlas comparisons and the two microservice samples. The output lists the workloads actually evaluated.

## Interpreting the primary result

On 2,403 calls across 496 retained tasks, changing the local rounding rule reduced unused assignments from 85 to 74 and increased logical policy changes from 1,257 to 1,258. Both reserve tests selected the same grants on those calls. The [full results](v2/README.md#reading-the-results) distinguish this rounding effect from the differences observed on the two service traces.

## Citation and acknowledgments

For version 2, use [CITATION.cff](CITATION.cff). The [archived version 1 software](https://doi.org/10.5281/zenodo.25431846) has its own identifier. Its original [citation and acknowledgments](https://github.com/h-rostaminia/TNC-Synth/blob/e2780fb764a4c6d8b69c57df10c0f7777070e520/README.md#citation) remain available with the earlier documentation.

The root-level demonstration and its original checks belong to version 1. See the [version 1 reproduction notes](REPRODUCING.md) and [third-party notices](NOTICE.md). Version 2 has a separate [test suite](v2/test_release.py) and [input attribution](v2/DATA.md). The [MIT license](v2/LICENSE) covers the version 2 software. Third-party datasets retain their own terms.

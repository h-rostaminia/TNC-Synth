#!/usr/bin/env python3

import csv
import itertools
import json
from pathlib import Path


# ============================================================
# Capability universe
# ============================================================

CAPABILITIES = (
    "auth",
    "customer-db",
    "report",
    "secret-vault",
    "egress",
)

P0 = frozenset(CAPABILITIES)


# ============================================================
# Fixed synthesis parameters
# ============================================================

ETA = 0.95

LAMBDA_EXPOSURE = 1.0
LAMBDA_RISK = 1.0
LAMBDA_CHANGE = 0.10


EXPOSURE_WEIGHT = {
    "auth": 0.35,
    "customer-db": 0.70,
    "report": 0.45,
    "secret-vault": 1.00,
    "egress": 1.00,
}


RISK_WEIGHT = {
    "auth": 0.20,
    "customer-db": 0.65,
    "report": 0.35,
    "secret-vault": 1.00,
    "egress": 1.00,
}


# ============================================================
# Future-operation scenarios
#
# Each operation contains:
#
# name = future network operation
# p    = probability / future-need evidence
# w    = task relevance weight
# req  = prerequisite capability set Req(u)
#
# ============================================================

SCENARIOS = {

    # --------------------------------------------------------
    # Binary / ground-truth validation scenarios
    # --------------------------------------------------------

    "customer_lookup": [
        {
            "name": "authenticate",
            "p": 1.0,
            "w": 1.0,
            "req": {"auth"},
        },
        {
            "name": "read_customer",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
            },
        },
    ],


    "customer_report_internal": [
        {
            "name": "authenticate",
            "p": 1.0,
            "w": 1.0,
            "req": {"auth"},
        },
        {
            "name": "read_customer",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
            },
        },
        {
            "name": "generate_report",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
            },
        },
    ],


    "customer_report_external": [
        {
            "name": "authenticate",
            "p": 1.0,
            "w": 1.0,
            "req": {"auth"},
        },
        {
            "name": "read_customer",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
            },
        },
        {
            "name": "generate_report",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
            },
        },
        {
            "name": "external_delivery",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
                "egress",
            },
        },
    ],


    "credential_audit_direct": [
        {
            "name": "authenticate",
            "p": 1.0,
            "w": 1.0,
            "req": {"auth"},
        },
        {
            "name": "read_secret",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "secret-vault",
            },
        },
        {
            "name": "write_audit_report",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "secret-vault",
                "report",
            },
        },
    ],


    "credential_audit_verified": [
        {
            "name": "authenticate",
            "p": 1.0,
            "w": 1.0,
            "req": {"auth"},
        },
        {
            "name": "verify_customer",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
            },
        },
        {
            "name": "read_secret",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "secret-vault",
            },
        },
        {
            "name": "write_audit_report",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "secret-vault",
                "report",
            },
        },
    ],


    "external_export_standard": [
        {
            "name": "authenticate",
            "p": 1.0,
            "w": 1.0,
            "req": {"auth"},
        },
        {
            "name": "read_customer",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
            },
        },
        {
            "name": "prepare_export",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
            },
        },
    ],


    "external_export_priority": [
        {
            "name": "authenticate",
            "p": 1.0,
            "w": 1.0,
            "req": {"auth"},
        },
        {
            "name": "read_customer",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
            },
        },
        {
            "name": "prepare_export",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
            },
        },
        {
            "name": "send_external",
            "p": 1.0,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
                "egress",
            },
        },
    ],


    # --------------------------------------------------------
    # Soft-probability stress cases
    # --------------------------------------------------------

    "soft_internal_report": [
        {
            "name": "authenticate",
            "p": 1.00,
            "w": 1.0,
            "req": {"auth"},
        },
        {
            "name": "read_customer",
            "p": 0.95,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
            },
        },
        {
            "name": "generate_report",
            "p": 0.85,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
            },
        },
        {
            "name": "possible_external_delivery",
            "p": 0.10,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
                "egress",
            },
        },
    ],


    "soft_audit_uncertain_customer": [
        {
            "name": "authenticate",
            "p": 1.00,
            "w": 1.0,
            "req": {"auth"},
        },
        {
            "name": "read_secret",
            "p": 0.90,
            "w": 1.0,
            "req": {
                "auth",
                "secret-vault",
            },
        },
        {
            "name": "verify_customer",
            "p": 0.20,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
            },
        },
        {
            "name": "write_report",
            "p": 0.80,
            "w": 1.0,
            "req": {
                "auth",
                "secret-vault",
                "report",
            },
        },
    ],


    "soft_external_export": [
        {
            "name": "authenticate",
            "p": 1.00,
            "w": 1.0,
            "req": {"auth"},
        },
        {
            "name": "read_customer",
            "p": 0.95,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
            },
        },
        {
            "name": "prepare_export",
            "p": 0.90,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
            },
        },
        {
            "name": "send_external",
            "p": 0.55,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
                "egress",
            },
        },
    ],
    "non_nested_local_optimum": [
        {
            "name": "rare_sensitive_egress",
            "p": 0.05,
            "w": 1.0,
            "req": {
                "auth",
                "egress",
                "secret-vault",
            },
        },
        {
            "name": "secondary_secret_access",
            "p": 0.25,
            "w": 1.0,
            "req": {
                "auth",
                "secret-vault",
            },
        },
        {
            "name": "rare_reporting_branch",
            "p": 0.03,
            "w": 1.0,
            "req": {
                "auth",
                "customer-db",
                "report",
            },
        },
        {
            "name": "primary_secret_access",
            "p": 0.90,
            "w": 1.0,
            "req": {
                "auth",
                "secret-vault",
            },
        },
    ],
}


# ============================================================
# Dependency-aware coverage
# ============================================================

def operation_covered(operation, capability_set):
    """
    Covered(u, C) = 1 iff Req(u) subseteq C
    """

    required = frozenset(
        operation["req"]
    )

    return required.issubset(
        capability_set
    )


def coverage(
    capability_set,
    operations,
):
    """
    F(C) =
        sum_j w_j p_j Covered(u_j, C)
        --------------------------------
        sum_j w_j p_j
    """

    denominator = sum(
        op["w"] * op["p"]
        for op in operations
    )

    if denominator <= 0:
        return 1.0

    numerator = sum(
        op["w"] * op["p"]
        for op in operations
        if operation_covered(
            op,
            capability_set,
        )
    )

    return numerator / denominator


# ============================================================
# Cost components
# ============================================================

def exposure_cost(capability_set):

    denominator = sum(
        EXPOSURE_WEIGHT.values()
    )

    numerator = sum(
        EXPOSURE_WEIGHT[c]
        for c in capability_set
    )

    return numerator / denominator


def risk_cost(capability_set):

    denominator = sum(
        RISK_WEIGHT.values()
    )

    numerator = sum(
        RISK_WEIGHT[c]
        for c in capability_set
    )

    return numerator / denominator


def change_cost(
    capability_set,
    previous_set,
):

    changed = (
        capability_set
        .symmetric_difference(
            previous_set
        )
    )

    return (
        len(changed)
        / len(P0)
    )


# ============================================================
# Objective
# ============================================================

def objective(
    capability_set,
    operations,
    previous_set=P0,
):

    return (
        LAMBDA_EXPOSURE
        * exposure_cost(
            capability_set
        )

        + LAMBDA_RISK
        * risk_cost(
            capability_set
        )

        + LAMBDA_CHANGE
        * change_cost(
            capability_set,
            previous_set,
        )
    )


def feasible(
    capability_set,
    operations,
):

    return (
        coverage(
            capability_set,
            operations,
        )
        >= ETA
    )


# ============================================================
# Minimality checks
# ============================================================

def feasible_single_removals(
    capability_set,
    operations,
):

    removable = []

    for capability in sorted(
        capability_set
    ):

        candidate = frozenset(
            capability_set
            - {capability}
        )

        if feasible(
            candidate,
            operations,
        ):
            removable.append(
                (
                    capability,
                    candidate,
                )
            )

    return removable


def is_one_minimal(
    capability_set,
    operations,
):

    return len(
        feasible_single_removals(
            capability_set,
            operations,
        )
    ) == 0


def is_local_objective_optimum(
    capability_set,
    operations,
    previous_set=P0,
):

    current_j = objective(
        capability_set,
        operations,
        previous_set,
    )

    for _, candidate in (
        feasible_single_removals(
            capability_set,
            operations,
        )
    ):

        candidate_j = objective(
            candidate,
            operations,
            previous_set,
        )

        if (
            candidate_j
            < current_j - 1e-12
        ):
            return False

    return True


# ============================================================
# Greedy synthesizer
# ============================================================

def greedy_synthesize(
    operations,
    previous_set=P0,
):

    current = frozenset(P0)

    history = []

    iteration = 0

    while True:

        iteration += 1

        current_j = objective(
            current,
            operations,
            previous_set,
        )

        candidates = []

        for capability in sorted(
            current
        ):

            candidate = frozenset(
                current
                - {capability}
            )

            candidate_coverage = (
                coverage(
                    candidate,
                    operations,
                )
            )

            if (
                candidate_coverage
                < ETA
            ):
                continue

            candidate_j = objective(
                candidate,
                operations,
                previous_set,
            )

            candidates.append(
                {
                    "removed":
                        capability,

                    "set":
                        candidate,

                    "coverage":
                        candidate_coverage,

                    "objective":
                        candidate_j,
                }
            )

        if not candidates:
            break

        candidates.sort(
            key=lambda x: (
                x["objective"],
                len(x["set"]),
                tuple(
                    sorted(
                        x["set"]
                    )
                ),
            )
        )

        best = candidates[0]

        if (
            best["objective"]
            >= current_j - 1e-12
        ):
            break

        history.append(
            {
                "iteration":
                    iteration,

                "removed":
                    best["removed"],

                "before":
                    sorted(current),

                "after":
                    sorted(
                        best["set"]
                    ),

                "coverage":
                    best[
                        "coverage"
                    ],

                "objective_before":
                    current_j,

                "objective_after":
                    best[
                        "objective"
                    ],
            }
        )

        current = best["set"]

    return {
        "set":
            current,

        "coverage":
            coverage(
                current,
                operations,
            ),

        "objective":
            objective(
                current,
                operations,
                previous_set,
            ),

        "one_minimal":
            is_one_minimal(
                current,
                operations,
            ),

        "local_objective_optimum":
            is_local_objective_optimum(
                current,
                operations,
                previous_set,
            ),

        "history":
            history,
    }


# ============================================================
# Exact oracle
# ============================================================

def all_subsets():

    for size in range(
        len(CAPABILITIES) + 1
    ):

        for subset in (
            itertools.combinations(
                CAPABILITIES,
                size,
            )
        ):

            yield frozenset(
                subset
            )


def exact_oracle(
    operations,
    previous_set=P0,
):

    feasible_sets = []

    evaluated_subsets = 0

    for candidate in (
        all_subsets()
    ):

        evaluated_subsets += 1

        candidate_coverage = (
            coverage(
                candidate,
                operations,
            )
        )

        if (
            candidate_coverage
            < ETA
        ):
            continue

        candidate_j = objective(
            candidate,
            operations,
            previous_set,
        )

        feasible_sets.append(
            {
                "set":
                    candidate,

                "coverage":
                    candidate_coverage,

                "objective":
                    candidate_j,
            }
        )

    if not feasible_sets:
        raise RuntimeError(
            "No feasible capability "
            "set exists."
        )

    feasible_sets.sort(
        key=lambda x: (
            x["objective"],
            len(x["set"]),
            tuple(
                sorted(
                    x["set"]
                )
            ),
        )
    )

    best = feasible_sets[0]

    return {
        **best,

        "evaluated_subsets":
            evaluated_subsets,

        "feasible_subsets":
            len(
                feasible_sets
            ),
    }


# ============================================================
# Optimality gap
# ============================================================

def optimality_gap(
    greedy_objective,
    oracle_objective,
):

    if (
        abs(oracle_objective)
        < 1e-12
    ):
        return 0.0

    return (
        greedy_objective
        - oracle_objective
    ) / abs(
        oracle_objective
    )


# ============================================================
# Scenario analysis
# ============================================================

def operation_summary(
    operations
):

    result = []

    for op in operations:

        result.append(
            {
                "name":
                    op["name"],

                "p":
                    op["p"],

                "w":
                    op["w"],

                "req":
                    sorted(
                        op["req"]
                    ),
            }
        )

    return result


def run_scenario(
    scenario_name,
    operations,
):

    greedy = greedy_synthesize(
        operations
    )

    oracle = exact_oracle(
        operations
    )

    gap = optimality_gap(
        greedy["objective"],
        oracle["objective"],
    )

    return {
        "scenario":
            scenario_name,

        "operations":
            operation_summary(
                operations
            ),

        "greedy_set":
            sorted(
                greedy["set"]
            ),

        "oracle_set":
            sorted(
                oracle["set"]
            ),

        "greedy_matches_oracle":
            greedy["set"]
            == oracle["set"],

        "coverage":
            greedy[
                "coverage"
            ],

        "greedy_objective":
            greedy[
                "objective"
            ],

        "oracle_objective":
            oracle[
                "objective"
            ],

        "optimality_gap":
            gap,

        "one_minimal":
            greedy[
                "one_minimal"
            ],

        "local_objective_optimum":
            greedy[
                "local_objective_optimum"
            ],

        "evaluated_subsets":
            oracle[
                "evaluated_subsets"
            ],

        "feasible_subsets":
            oracle[
                "feasible_subsets"
            ],

        "greedy_history":
            greedy[
                "history"
            ],
    }


# ============================================================
# Main
# ============================================================

def main():

    output_dir = Path(
        "results/"
        "synthesis_dependency_v3"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for (
        scenario_name,
        operations
    ) in SCENARIOS.items():

        result = run_scenario(
            scenario_name,
            operations,
        )

        results.append(
            result
        )

    metadata = {
        "capabilities":
            list(
                CAPABILITIES
            ),

        "eta":
            ETA,

        "lambda_exposure":
            LAMBDA_EXPOSURE,

        "lambda_risk":
            LAMBDA_RISK,

        "lambda_change":
            LAMBDA_CHANGE,

        "exposure_weight":
            EXPOSURE_WEIGHT,

        "risk_weight":
            RISK_WEIGHT,

        "scenario_count":
            len(
                SCENARIOS
            ),

        "oracle_search_space":
            2
            ** len(
                CAPABILITIES
            ),

        "coverage_definition":
            (
                "sum(w*p*Covered)"
                "/sum(w*p), "
                "Covered=1 iff "
                "Req(u) subseteq C"
            ),
    }

    report = {
        "metadata":
            metadata,

        "results":
            results,
    }

    with open(
        output_dir
        / "results.json",

        "w",

        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    with open(
        output_dir
        / "summary.csv",

        "w",

        newline="",

        encoding="utf-8",
    ) as f:

        fieldnames = [
            "scenario",
            "greedy_set",
            "oracle_set",
            "greedy_matches_oracle",
            "coverage",
            "greedy_objective",
            "oracle_objective",
            "optimality_gap",
            "one_minimal",
            "local_objective_optimum",
            "evaluated_subsets",
            "feasible_subsets",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in results:

            writer.writerow(
                {
                    "scenario":
                        result[
                            "scenario"
                        ],

                    "greedy_set":
                        ",".join(
                            result[
                                "greedy_set"
                            ]
                        ),

                    "oracle_set":
                        ",".join(
                            result[
                                "oracle_set"
                            ]
                        ),

                    "greedy_matches_oracle":
                        result[
                            "greedy_matches_oracle"
                        ],

                    "coverage":
                        result[
                            "coverage"
                        ],

                    "greedy_objective":
                        result[
                            "greedy_objective"
                        ],

                    "oracle_objective":
                        result[
                            "oracle_objective"
                        ],

                    "optimality_gap":
                        result[
                            "optimality_gap"
                        ],

                    "one_minimal":
                        result[
                            "one_minimal"
                        ],

                    "local_objective_optimum":
                        result[
                            "local_objective_optimum"
                        ],

                    "evaluated_subsets":
                        result[
                            "evaluated_subsets"
                        ],

                    "feasible_subsets":
                        result[
                            "feasible_subsets"
                        ],
                }
            )

    print(
        "=== TNC-Synth "
        "Dependency-Aware Synthesis V3 ==="
    )

    print(
        "P0=",
        sorted(P0),
    )

    print(
        f"ETA={ETA} "
        f"lambda_E="
        f"{LAMBDA_EXPOSURE} "
        f"lambda_R="
        f"{LAMBDA_RISK} "
        f"lambda_change="
        f"{LAMBDA_CHANGE}"
    )

    print(
        "Oracle search space="
        f"{2 ** len(CAPABILITIES)}"
    )

    print()

    oracle_matches = 0

    zero_gap = 0

    one_minimal_count = 0

    for result in results:

        print(
            f"[{result['scenario']}]"
        )

        print(
            "  greedy =",
            result[
                "greedy_set"
            ],
        )

        print(
            "  oracle =",
            result[
                "oracle_set"
            ],
        )

        print(
            "  coverage = "
            f"{result['coverage']:.4f}"
        )

        print(
            "  J_greedy = "
            f"{result['greedy_objective']:.6f}"
        )

        print(
            "  J_oracle = "
            f"{result['oracle_objective']:.6f}"
        )

        print(
            "  gap = "
            f"{result['optimality_gap']:.6%}"
        )

        print(
            "  1-minimal = "
            f"{result['one_minimal']}"
        )

        print(
            "  local-opt = "
            f"{result['local_objective_optimum']}"
        )

        print(
            "  feasible subsets = "
            f"{result['feasible_subsets']}"
            "/32"
        )

        print()

        if (
            result[
                "greedy_matches_oracle"
            ]
        ):
            oracle_matches += 1

        if (
            abs(
                result[
                    "optimality_gap"
                ]
            )
            < 1e-12
        ):
            zero_gap += 1

        if (
            result[
                "one_minimal"
            ]
        ):
            one_minimal_count += 1

    print(
        "Summary:"
    )

    print(
        "  scenarios =",
        len(results),
    )

    print(
        "  greedy==oracle =",
        f"{oracle_matches}/"
        f"{len(results)}",
    )

    print(
        "  zero optimality gap =",
        f"{zero_gap}/"
        f"{len(results)}",
    )

    print(
        "  1-minimal =",
        f"{one_minimal_count}/"
        f"{len(results)}",
    )

    print(
        "outputs:",
        output_dir,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
TNC-Synth deterministic capability-set -> CiliumNetworkPolicy compiler.

Current lab mapping:
  capability       destination pod label        port/protocol
  -----------------------------------------------------------
  auth             app=auth                     8000/TCP
  customer-db      app=customer-db              8000/TCP
  report           app=report                   8000/TCP
  secret-vault     app=secret-vault             8000/TCP
  egress           app=egress                   8000/TCP

The policy always permits DNS to CoreDNS.
Once this CNP selects app=agent, all other egress is denied unless permitted
by another Cilium/Kubernetes policy. Therefore old policies selecting the
agent must be checked before live enforcement.
"""

import argparse
import hashlib
import json
from pathlib import Path


CAPABILITIES = (
    "auth",
    "customer-db",
    "report",
    "secret-vault",
    "egress",
)

NAMESPACE = "tnc-lab"
POLICY_NAME = "tnc-runtime-agent-egress"


def parse_capabilities(text):
    if not text.strip():
        return []

    values = [
        x.strip()
        for x in text.split(",")
        if x.strip()
    ]

    unknown = sorted(
        set(values) - set(CAPABILITIES)
    )

    if unknown:
        raise SystemExit(
            "Unknown capabilities: "
            + ", ".join(unknown)
        )

    # Canonical fixed order for reproducibility.
    return [
        c for c in CAPABILITIES
        if c in set(values)
    ]


def capability_hash(capabilities):
    canonical = ",".join(capabilities)
    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def compile_policy(capabilities):
    capability_selectors = [
        {
            "matchLabels": {
                "k8s:io.kubernetes.pod.namespace":
                    NAMESPACE,
                "k8s:app":
                    capability,
            }
        }
        for capability in capabilities
    ]

    egress = [
        {
            "toEndpoints": [
                {
                    "matchLabels": {
                        "k8s:io.kubernetes.pod.namespace":
                            "kube-system",
                        "k8s:k8s-app":
                            "kube-dns",
                    }
                }
            ],
            "toPorts": [
                {
                    "ports": [
                        {
                            "port": "53",
                            "protocol": "UDP",
                        },
                        {
                            "port": "53",
                            "protocol": "TCP",
                        },
                    ]
                }
            ],
        }
    ]

    if capability_selectors:
        egress.append(
            {
                "toEndpoints":
                    capability_selectors,

                "toPorts": [
                    {
                        "ports": [
                            {
                                "port": "8000",
                                "protocol": "TCP",
                            }
                        ]
                    }
                ],
            }
        )

    canonical = ",".join(capabilities)

    policy = {
        "apiVersion": "cilium.io/v2",
        "kind": "CiliumNetworkPolicy",

        "metadata": {
            "name": POLICY_NAME,
            "namespace": NAMESPACE,

            "annotations": {
                "tnc-synth.io/compiler-version":
                    "1",

                "tnc-synth.io/capabilities":
                    canonical,

                "tnc-synth.io/capability-sha256":
                    capability_hash(
                        capabilities
                    ),
            },
        },

        "spec": {
            "endpointSelector": {
                "matchLabels": {
                    "k8s:app": "agent",
                }
            },

            "egress":
                egress,
        },
    }

    return policy


def yaml_scalar(value):
    # All generated scalar values are strings.
    return json.dumps(str(value))


def emit_yaml(policy):
    """
    Tiny deterministic YAML emitter specialized for this manifest.
    Avoids an external PyYAML dependency.
    """
    caps = policy["metadata"]["annotations"][
        "tnc-synth.io/capabilities"
    ]
    cap_hash = policy["metadata"]["annotations"][
        "tnc-synth.io/capability-sha256"
    ]

    lines = [
        "apiVersion: cilium.io/v2",
        "kind: CiliumNetworkPolicy",
        "metadata:",
        f"  name: {POLICY_NAME}",
        f"  namespace: {NAMESPACE}",
        "  annotations:",
        '    tnc-synth.io/compiler-version: "1"',
        f"    tnc-synth.io/capabilities: {yaml_scalar(caps)}",
        f"    tnc-synth.io/capability-sha256: {yaml_scalar(cap_hash)}",
        "spec:",
        "  endpointSelector:",
        "    matchLabels:",
        '      k8s:app: "agent"',
        "  egress:",
        "    - toEndpoints:",
        "        - matchLabels:",
        '            k8s:io.kubernetes.pod.namespace: "kube-system"',
        '            k8s:k8s-app: "kube-dns"',
        "      toPorts:",
        "        - ports:",
        '            - port: "53"',
        '              protocol: "UDP"',
        '            - port: "53"',
        '              protocol: "TCP"',
    ]

    capabilities = parse_capabilities(caps)

    if capabilities:
        lines += [
            "    - toEndpoints:",
        ]

        for capability in capabilities:
            lines += [
                "        - matchLabels:",
                f'            k8s:io.kubernetes.pod.namespace: "{NAMESPACE}"',
                f'            k8s:app: "{capability}"',
            ]

        lines += [
            "      toPorts:",
            "        - ports:",
            '            - port: "8000"',
            '              protocol: "TCP"',
        ]

    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--allow",
        required=True,
        help=(
            "Comma-separated capability set, "
            "e.g. auth,customer-db,report"
        ),
    )

    ap.add_argument(
        "--output",
        default="results/runtime_policy/"
                "tnc-runtime-agent-egress.yaml",
    )

    ap.add_argument(
        "--json-output",
        default=None,
    )

    args = ap.parse_args()

    capabilities = parse_capabilities(
        args.allow
    )

    policy = compile_policy(
        capabilities
    )

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        emit_yaml(policy),
        encoding="utf-8",
    )

    if args.json_output:
        json_output = Path(
            args.json_output
        )

        json_output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        json_output.write_text(
            json.dumps(
                policy,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print(
        "TNC-Synth policy compiler completed"
    )

    print(
        "allowed capabilities:",
        capabilities,
    )

    print(
        "capability SHA-256:",
        capability_hash(
            capabilities
        ),
    )

    print(
        "policy:",
        output,
    )


if __name__ == "__main__":
    main()

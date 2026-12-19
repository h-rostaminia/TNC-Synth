"""Offline demo of workflow synthesis and three store dispatch policies."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from store.decision import METHODS, after, select, suggest
from store.schedule import schedule
from synthesis.tnc_policy_compiler import compile_policy
from synthesis.tnc_synthesizer_v3 import greedy_synthesize


def static_store():
    """Regenerate the scripts. These three policies need no learned coefficients."""
    catalog = json.loads((Path(__file__).parent / "store/catalog.json").read_bytes())
    destinations = {m: name for name, row in catalog["grpc"].items() for m in row["methods"]}
    cases = schedule()["cases"]
    for arm in ("All", "Exact1", "Fixed3"):
        stats = Counter()
        for case in cases:
            methods = [METHODS[op] for op in case["ops"]]
            targets = [destinations[m] for m in methods]
            previous = set()
            basket = False
            for i, current in enumerate(targets):
                rank = suggest(arm, None, case["task"], methods[:i], basket)
                chosen = select(arm, previous, rank, current, basket, i)
                if i >= 2:
                    # Use future destinations solely for retrospective scoring.
                    needed = set(targets[i:i+2])
                    stats.update(decisions=1, excess=len(chosen - needed),
                                 retained=len(chosen & needed), changes=int(chosen != previous))
                previous = after(arm, chosen)
                if methods[i] == "AddItem":
                    basket = True
                if methods[i] in ("EmptyCart", "PlaceOrder"):
                    basket = False
        yield arm, stats


def main():
    print("Five-service example with illustrative demand scores")
    for route, export in (("Internal", 0.01), ("External", 0.9)):
        ops = [dict(name="report", req={"report"}, p=0.95, w=1.0),
               dict(name="send", req={"egress"}, p=export, w=1.0)]
        result = greedy_synthesize(ops)
        policy = compile_policy(sorted(result["set"]))
        print(f"{route:10} {policy['metadata']['annotations']['tnc-synth.io/capabilities']}")
    print("\n24 scripted shopping routes, assuming all preceding calls succeed")
    print("Policy     Decisions   Excess   Retained   Changes")
    for arm, t in static_store():
        print(f"{arm:10} {t['decisions']:9} {t['excess']:8} {t['retained']:10} {t['changes']:9}")


if __name__ == "__main__":
    main()

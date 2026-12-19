"""Replay store decisions and summarize the paired withdrawal observations."""
from collections import Counter, defaultdict
from io import BytesIO
import json
from zipfile import ZipFile

from store.decision import CART, ORDER, METHODS, after, select, suggest
from store.schedule import schedule
from .holdout import check
from .inputs import SHA256


def load(inputs, step, name, status):
    archive = f"TNC-R7-Step{step}.zip"
    report = json.loads(inputs[f"TNC-R7-{name}.json"])
    check(report["status"] == status and report["bundle_sha256"] == SHA256[archive],
          "run and controller do not match")
    with ZipFile(BytesIO(inputs[archive])) as bundle:
        ranker = json.loads(bundle.read("rank.json"))
        catalog = json.loads(bundle.read("catalog.json"))
    method_service = {m: s for s, spec in catalog["grpc"].items() for m in spec["methods"]}
    check(report["plan"]["cases"] == schedule()["cases"], "script mismatch")
    return report, ranker, method_service


def decisions(session, case, ranker, method_service, policy):
    """Use only the current authorized call and prior observations for selection."""
    check(session["end"] == "complete", "unfinished session")
    previous, basket = set(), False
    rows = session["rows"]
    for i, (row, op) in enumerate(zip(rows, case["ops"], strict=True)):
        method = METHODS[op]
        target = method_service[method]
        ranking = suggest(policy, ranker, case["task"], rows[:i], basket)
        chosen = select(policy, previous, ranking, target, basket, i)
        check(row["method"] == method and row["service"] == target, "operation identity")
        check(row["state"] == "verified" and row["grpc"] == "OK", "unverified operation")
        check(target in chosen and sorted(chosen) == row["selected"], "selection mismatch")
        check((chosen != previous) == row["changed"], "dispatch mismatch")
        yield i, row, chosen
        previous = after(policy, chosen)
        if op == "add":
            basket = True
        if op in ("empty", "checkout"):
            basket = False


def dispatch(inputs):
    report, model, services = load(inputs, 2, "stress", "stress_complete")
    totals = defaultdict(Counter)
    seen = set()
    for s in report["sessions"]:
        arm, load_size, case_id = s["arm"], s["load"], s["case"]
        key = (load_size, arm, case_id)
        check(key not in seen, "duplicate dispatch script")
        seen.add(key)
        case = report["plan"]["cases"][case_id - 1]
        tally = totals[load_size, arm]
        for i, row, chosen in decisions(s, case, model, services, arm):
            tally["calls"] += 1
            if i < 2:
                continue
            # The next call is used only to score the decision after selection.
            needed = {x["service"] for x in s["rows"][i:i+2]}
            tally.update(post=1, extra=len(chosen - needed), retained=len(chosen & needed),
                         changes=int(row["changed"]))
    expected = {"All": (1244, 394, 0), "Exact1": (0, 234, 205),
                "Fixed3": (281, 283, 156), "Logit3": (276, 288, 151)}
    check(len(seen) == 192, "dispatch session count")
    for size in (1, 4):
        for arm, want in expected.items():
            t = totals[size, arm]
            check((t["calls"], t["post"], t["extra"], t["retained"], t["changes"])
                  == (282, 234, *want), "dispatch totals")
        base, logit, exact = (totals[size, arm] for arm in ("All", "Logit3", "Exact1"))
        reduction = 1 - logit["extra"] / base["extra"]
        delta = exact["changes"] - logit["changes"]
        print(f"Dispatch {size}  Excess {base['extra']} -> {logit['extra']} ({reduction:.2%} less). "
              f"Exact1 needed {delta} additional changes per {logit['post']} decisions.")


def withdrawal(inputs):
    report, model, services = load(inputs, 5, "confirm", "confirm_complete")
    samples = defaultdict(dict)
    seen = set()
    calls = 0
    for s in report["sessions"]:
        key = (s["load"], s["arm"], s["case"])
        check(key not in seen, "duplicate withdrawal script")
        seen.add(key)
        case = report["plan"]["cases"][s["case"] - 1]
        for i, row, chosen in decisions(s, case, model, services, "Logit3"):
            calls += 1
            if row["service"] not in (CART, ORDER):
                continue
            check(chosen == {row["service"]} and row["watch"]["target"] == row["service"],
                  "sensitive operation not isolated")
            client = report["clients"][s["client"]]
            write = client["writes"][client["checks"][row["close"]]["policy"]]
            path = {"Guarded": "guarded_remove", "Reference": "replace"}[s["arm"]]
            check(not write["selected"] and write["path"] == path, "withdrawal path")
            attempts = row["watch"]["events"]
            ok = [e for e in attempts if e["state"] == "connected"]
            rest = attempts[len(ok):]
            check(ok and ok == attempts[:len(ok)] and len(rest) >= 2
                  and all(e["state"] == "timeout" for e in rest), "incomplete withdrawal")
            pair = (s["case"], s["client"], i)
            samples[s["load"], s["arm"]][pair] = ok[-1]["end_ms"]
    check((len(seen), calls) == (96, 1128), "withdrawal session and call counts")
    for size, expected in [(1, (456.142, 155.644)), (4, (656.874, 206.515))]:
        a, b = samples[size, "Reference"], samples[size, "Guarded"]
        check(len(a) == 64 and a.keys() == b.keys(), "unmatched observations")
        check(all(b[k] < a[k] for k in a), "check the paired observations")
        # Nearest-rank p50 takes the 32nd observation out of 64.
        ref, guarded = (sorted(x.values())[(len(x)-1)//2] for x in (a, b))
        check((ref, guarded) == expected, "last-success p50")
        print(f"Withdraw {size}  Last new connection p50 {ref:.3f} -> {guarded:.3f} ms "
              f"({1-guarded/ref:.1%} less).")
    print(f"Withdrawal  {len(seen)} complete sessions, {calls} calls, 128 matched pairs.")

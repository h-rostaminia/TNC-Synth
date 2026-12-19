"""Recompute the familiar and unfamiliar workflow comparisons offline."""
from collections import Counter, defaultdict
from functools import lru_cache
import json

from synthesis.tnc_synthesizer_v3 import CAPABILITIES, greedy_synthesize, exact_oracle
from .model import predictor


def check(ok, message):
    if not ok:
        raise ValueError(message)


def select(values):
    operations = [dict(name=c, req={c}, p=p, w=1.0) for c, p in zip(CAPABILITIES, values, strict=True)]
    plan = greedy_synthesize(operations)["set"]
    check(plan == exact_oracle(operations)["set"], "greedy and oracle disagree on this input")
    return plan


def familiar(inputs):
    train = [json.loads(row) for row in inputs["dataset/predictor_split/train.jsonl"].splitlines()]
    stats = json.loads(inputs["results/residual_gru/metrics.json"])
    threshold = stats["validation_threshold"]
    score = predictor(inputs["results/residual_gru/model.pt"], train)
    totals, positives = Counter(), Counter()
    training_ids = set()
    for r in train:
        training_ids.add(r["execution_id"])
        for history in (None, tuple(r["trajectory"])):
            key = r["task_id"], r["current_step"], history, r["candidate_capability"]
            totals[key] += 1
            positives[key] += r["future_label"]

    @lru_cache(maxsize=128)
    def plans(task, step, history):
        def freq(cap, prefix):
            key = (task, step, prefix, cap)
            return positives[key] / totals[key]
        prior = [freq(c, None) for c in CAPABILITIES]
        prefix = [freq(c, history) for c in CAPABILITIES]
        raw = [score(history, step, c, p) for c, p in zip(CAPABILITIES, prior, strict=True)]
        gated = [p if p >= threshold else 0 for p in raw]
        return tuple(select(values) for values in (prior, prefix, raw, gated))

    states = defaultdict(dict)
    for line in inputs["dataset/synthesis_holdout_h2.jsonl"].splitlines():
        r = json.loads(line)
        check(r["execution_id"] not in training_ids, "overlap between train and holdout")
        key = r["execution_id"], r["task_id"], r["current_step"], tuple(r["trajectory"])
        states[key][r["candidate_capability"]] = r["future_label"]
    count = len({k[0] for k in states})
    check((count, len(states)) == (1000, 4773), "holdout size")
    extra = Counter()
    required = 0
    for (_, task, step, history), labels in states.items():
        check(set(labels) == set(CAPABILITIES), "missing candidate")
        need = {c for c, y in labels.items() if y}
        required += len(need)
        choices = plans(task, step, history)
        check(choices[1] == choices[3], "prefix and gated selections differ")
        for method, chosen in zip(("frequency", "prefix", "raw", "gated"), choices, strict=True):
            check(need <= chosen, "missing a required service")
            extra[method] += len(chosen - need)
    check(required == 6434 and extra == dict(frequency=1694, prefix=1214, raw=4059, gated=1214),
          "holdout totals")
    reduction = 1 - extra["gated"] / extra["frequency"]
    print(f"Familiar    {count} executions, {required} requirements, 0 omitted. "
          f"Excess {extra['frequency']} -> {extra['gated']} ({reduction:.2%} less). Prefix matched.")


def unseen(inputs):
    plan = json.loads(inputs["frozen-plan.json"])["decisions"]
    rows = [json.loads(row) for row in inputs["measurements.jsonl"].splitlines()]
    groups = defaultdict(list)
    routes = set()
    missed = slots = 0
    for d, r in zip(plan, rows, strict=True):
        check(all(d[k] == r[k] for k in ("arm", "route", "step", "selected")), "unpaired records")
        if d["arm"] != "novel_step_prior":
            continue
        routes.add(d["route"])
        chosen = frozenset(d["selected"])
        groups[tuple(d["history"])].append((chosen, r["target"]))
        missed += r["target"] not in chosen
        slots += len(chosen)
    best = 0
    for group in groups.values():
        sizes = {len(a) for a, _ in group}
        check(len(sizes) == 1, "inconsistent prefix budget")
        demands = Counter(t for _, t in group)
        best += len(group) - sum(n for _, n in demands.most_common(sizes.pop()))
    check((len(routes), len(groups), sum(map(len, groups.values())), slots, missed, best)
          == (15, 13, 53, 72, 27, 20), "unseen-route counts")
    print(f"Unseen      {len(routes)} routes, {missed} immediate omissions. "
          f"Best possible at the same per-history sizes: {best}.")

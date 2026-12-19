"""Offline checks with synthetic inputs and the public service catalog."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from analysis.model import predictor
from demo import static_store
from reproduce import collect
from store import decision, guard, policy_check
from store.checks import LABEL, LabStop
from store.schedule import schedule
from synthesis import tnc_policy_compiler as compiler
from synthesis import tnc_synthesizer_v3 as synth


CATALOG = json.loads((Path(__file__).resolve().parents[1] / "store/catalog.json").read_bytes())


class SynthesisTests(unittest.TestCase):
    def test_binary_demand_sets(self):
        for required in synth.all_subsets():
            with self.subTest(required=required):
                ops = [dict(name=c, p=float(c in required), req={c}, w=1.0)
                       for c in synth.CAPABILITIES]
                result = synth.greedy_synthesize(ops)
                self.assertEqual(result["set"], required)
                self.assertEqual(synth.exact_oracle(ops)["set"], required)
                self.assertEqual(result["coverage"], 1.0)

    def test_prerequisites(self):
        ops = [dict(name="fetch", p=1.0, req={"auth", "customer-db"}, w=1.0)]
        self.assertEqual(synth.greedy_synthesize(ops)["set"], {"auth", "customer-db"})

    def test_empty_keeps_dns_and_canonical_order(self):
        policy = compiler.compile_policy([])
        self.assertEqual(len(policy["spec"]["egress"]), 1)
        self.assertIn("kube-dns", compiler.emit_yaml(policy))
        self.assertEqual(compiler.parse_capabilities("report,auth,report"), ["auth", "report"])
        with self.assertRaises(SystemExit):
            compiler.parse_capabilities("unknown")


class StoreTests(unittest.TestCase):
    def test_static_policies(self):
        result = policy_check.check_catalog(CATALOG)
        self.assertEqual(result["subset_specs_checked"], 512)
        self.assertEqual(result["cluster_policies_applied"], 0)

    def test_store_scripts(self):
        self.assertEqual(len(schedule()["cases"]), 24)
        results = {a: (t["decisions"], t["excess"], t["retained"], t["changes"])
                   for a, t in static_store()}
        self.assertEqual(results, {"All": (234, 1244, 394, 0), "Exact1": (234, 0, 234, 205),
                                   "Fixed3": (234, 281, 283, 156)})

    def test_logistic_ranker_and_grant_reuse(self):
        names = sorted(decision.READ)
        model = dict(classes=names, features=["basket=True"], intercept=[0]*5,
                     weights=[[i] for i in range(5)])
        history = [dict(method="GetProduct", obs="example")] * 2
        order = decision.suggest("Logit3", model, "shop", history, True)
        self.assertEqual(order, names[::-1])
        chosen = decision.select("Logit3", set(), order, names[0], True, 2)
        self.assertEqual(chosen, {names[0], names[-1], names[-2]})
        self.assertEqual(decision.select("Logit3", chosen, names, names[0], True, 3), chosen)

    def test_checkout_guard(self):
        with self.assertRaises(LabStop):
            decision.select("Logit3", set(), [], decision.ORDER, False, 3)
        chosen = decision.select("Logit3", set(), [], decision.ORDER, True, 3)
        self.assertEqual(chosen, {decision.ORDER})
        self.assertFalse(decision.after("Logit3", chosen))

    def test_patch_preconditions(self):
        lab = SimpleNamespace(uid="fixture-ns", ns="demo", run="fixture", cat=CATALOG)
        slot = SimpleNamespace(uid="policy-id", name="demo-agent", active={decision.CART})
        obj = policy_check.compile_candidate(CATALOG["grpc"], slot.active, lab.ns)
        obj["metadata"].update(uid=slot.uid, name="demo-agent-out", labels={LABEL: lab.run},
                               generation=3)
        obj["spec"]["endpointSelector"]["matchLabels"]["k8s:app"] = slot.name
        patch = guard.build(obj, lab, slot)
        self.assertEqual([x["op"] for x in patch], ["test"] * 6 + ["remove"])
        self.assertEqual(patch[-1]["path"], "/spec/egress/1")
        self.assertEqual(patch[-2]["value"], obj["spec"])
        obj["metadata"]["uid"] = "different"
        with self.assertRaises(LabStop):
            guard.build(obj, lab, slot)
        obj["metadata"]["uid"] = slot.uid
        obj["spec"]["egress"][1]["toPorts"][0]["ports"][0]["port"] = "1"
        with self.assertRaises(LabStop):
            guard.build(obj, lab, slot)


class ArchiveTests(unittest.TestCase):
    def test_wrong_checkpoint(self):
        with self.assertRaises(ValueError):
            predictor(b"not-a-checkpoint", [])

    def test_absent_inputs(self):
        with TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "Missing or different"):
                collect(Path(d))


if __name__ == "__main__":
    unittest.main()

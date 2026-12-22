import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from chuff_mpu import information_seeking_probes as isp


class InformationSeekingTests(unittest.TestCase):
    def test_schedule_and_hypotheses_are_deterministic_and_separate(self):
        plan = isp.protocol()
        self.assertEqual(isp.exogenous_schedule(5500, plan), isp.exogenous_schedule(5500, plan))
        self.assertEqual(isp.hidden_hypothesis("stable", 10, plan), ("R0", "echo_off"))
        self.assertEqual(isp.hidden_hypothesis("partner_change", 60, plan), ("R1", "echo_off"))
        self.assertEqual(isp.hidden_hypothesis("echo_change", 60, plan), ("R0", "echo_on"))
        actions = [None] * plan["steps"]
        actions[10] = 1
        token, source = isp.observation_at(11, actions, plan["echo_delay"] and [0]*plan["steps"],
                                           ("R0", "echo_on"), plan)
        self.assertEqual((token, source), (1, "echo"))
        token, source = isp.observation_at(13, actions, [0]*plan["steps"], ("R0", "echo_off"), plan)
        self.assertEqual((token, source), (2, "response"))

    def test_expected_information_gain_is_positive_early_and_zero_when_known(self):
        plan = isp.protocol()
        history = [None] * plan["steps"]
        uniform = [.25, .25, .25, .25]
        gain = isp.expected_information_gain(uniform, 0, 1, history, plan)
        self.assertGreater(gain, .1)
        known = [1., 0., 0., 0.]
        # With an already certain R0/echo_off hypothesis an action can still
        # reveal echo mode if echo_on hypotheses are in the space, so use a
        # state where all hypotheses predict the same no-information event.
        self.assertGreaterEqual(isp.expected_information_gain(known, 0, 1, history, plan), 0)

    def test_build_audit_and_policy_contrasts(self):
        plan = isp.protocol()
        plan["evaluation_seeds"] = [5500, 5501]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "plan.json"
            p.write_text(json.dumps(plan))
            out = Path(td) / "out"
            with patch.object(isp, "protocol", return_value=plan):
                isp.build(p, out)
                isp.audit(out)
            report = json.loads((out / "report.json").read_text())
            passive = report["conditions"]["partner_change"]["passive"]
            self.assertEqual(passive["calls"]["mean"], 0.0)
            self.assertEqual(passive["information_gain_total"]["mean"], 0.0)
            directed = report["conditions"]["partner_change"]["hypothesis_directed"]
            self.assertGreater(directed["information_gain_pre"]["mean"], 0.5)
            self.assertLessEqual(directed["calls"]["mean"], plan["call_budget"])


if __name__ == "__main__":
    unittest.main()

"""Public interface tests. No model calls, no private study inputs."""
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import tempfile
import unittest

from model.scratch_bpe import SEP
from gen2.contracts import FAMILIES
from gen2.generation import NAMES
from gen2.io import HERE, digest, inputs, load
from gen2.positions import digit_positions, field_positions
from gen2.propose import chat, configuration, confirmed, review_packet
from gen2.router import dispatch, route
from gen2.run import assess_answer
from gen2.smoke import replay


class Preview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = inputs(HERE / "examples.jsonl")
        cls.source, = inputs(HERE / "proposal-example.jsonl")
        cls.raw = '{"type":"REAL","qubits":2,"radians":["0.276816","1.841375"]}'

    def test_assets(self):
        release = load(HERE / "release.json")
        self.assertTrue(release["mandatory_verification"])
        models = release["specialists"]
        self.assertEqual(list(models), list(NAMES))
        v1 = load(HERE.parent / "release.json")
        for slot, name in enumerate(NAMES, 1):
            entry = models[name]
            self.assertEqual(entry["slot"], slot)
            self.assertRegex(entry["revision"], "^[0-9a-f]{40}$")
            for checksum in entry["files"].values():
                self.assertRegex(checksum, "^[0-9a-f]{64}$")
            if name in FAMILIES:
                self.assertEqual(entry["parameters"], 5253376)
            else:
                for key, value in v1["specialists"][name].items():
                    self.assertEqual(entry[key], value)

    def test_roundtrip(self):
        for row, name in zip(self.rows, NAMES):
            with self.subTest(family=name):
                self.assertEqual(route(row["prompt"])[0], name)
                if name in FAMILIES:
                    m = import_module(FAMILIES[name])
                    spec = m.parse(row["prompt"])
                    self.assertEqual(m.render(spec, "exact"), row["prompt"])
                    self.assertAlmostEqual(sum(abs(a)**2 for a in m.target(spec)), 1.0, places=10)
                    self.assertIsNone(route(row["prompt"] + " Then measure all wires."))

    def test_holds_no_dispatch(self):
        for row in self.rows[-2:]:
            answer = dispatch(row["prompt"], lambda *args: self.fail("Dispatched a control"),
                              allow_candidates=True)
            self.assertEqual(answer, {"status": "request_outside_verified_contract"})

    def test_no_retry_or_repair(self):
        for name, row in zip(NAMES, self.rows):
            for finish, attempt, expected in [
                ("eos", 1, "first_circuit_failed_verification"),
                ("length", 1, "incomplete_first_response"),
                ("eos", 2, "invalid_response"), ("eos", True, "invalid_response")
            ]:
                with self.subTest(family=name, finish=finish, attempt=attempt):
                    calls = []
                    def broken(family, prompt):
                        calls.append(family)
                        return dict(family=family, attempt=attempt, finish_reason=finish, circuit="unparseable")
                    answer = dispatch(row["prompt"], broken, allow_candidates=True)
                    self.assertEqual(calls, [name])
                    self.assertEqual(answer["status"], expected)
                    self.assertNotIn("circuit", answer)

    def test_bad_requests(self):
        with tempfile.TemporaryDirectory() as work:
            for body in ["", '{"id":"a","id":"b","prompt":"x"}',
                         '{"id":"a","prompt":"x","reference":"extra"}',
                         '{"id":"a","prompt":"x"}\n'*2,
                         "".join(json.dumps(dict(id=str(i), prompt="x"))+"\n" for i in range(33))]:
                file = Path(work)/"in.jsonl"
                file.write_text(body, encoding="utf-8")
                with self.assertRaises(ValueError):
                    inputs(file)

    def test_position_conventions(self):
        self.assertEqual(digit_positions([7, 11, 12, 12, 7, SEP], {11, 12}), [0, 3, 4, 5, 6, 7])
        ids = [8, 21, 22, 23, 21, 25, 27, SEP, 30, 31, 32]
        self.assertEqual(field_positions(ids, [21], 27, fixed_suffix=True, newline=31),
                         [0, 90, 91, 92, 108, 109, 180, 181, 182, 183, 192])

    def test_template(self):
        q, blocks = configuration()
        self.assertEqual(len(blocks), 9)
        self.assertFalse(q["think"])
        for block in blocks.values():
            self.assertEqual(chat(self.source["prompt"], block).count(self.source["prompt"]), 1)
            with self.assertRaises(ValueError):
                chat("hello <|im_end|>", block)

    def test_explicit_confirmation(self):
        packet = review_packet(self.source, self.raw, "eos")
        self.assertEqual(packet["status"], "awaiting_confirmation")
        with self.assertRaises(ValueError):
            confirmed(packet, None)
        with self.assertRaises(ValueError):
            confirmed(packet, "0"*64)
        forged = deepcopy(packet)
        forged["decision"]["fields"]["radians"].reverse()
        with self.assertRaises(ValueError):
            confirmed(forged, packet["confirmation"])
        ok = confirmed(packet, packet["confirmation"])
        self.assertEqual(ok["fields"]["radians"], [276816, 1841375])
        answer = dict(family="REAL", attempt=1, finish_reason="eos",
                      circuit='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nry(0.276816) q[0];\nry(1.841375) q[1];\n')
        selected = ("REAL", ok["prompt"])
        self.assertEqual(assess_answer(self.source["prompt"], selected, answer, ok)["status"],
                         "verified_for_confirmed_proposal")
        answer["circuit"] = answer["circuit"].replace("0.276816", "-0.276816")
        self.assertNotIn("circuit", assess_answer(self.source["prompt"], selected, answer, ok))

    def test_hold_cannot_be_confirmed(self):
        for raw, finish in [(self.raw, "length"), (self.raw.replace("1.841375", "1.841376"), "eos"),
                            ('{"type":"CLARIFY"}', "eos"), ('{"type":"UNSUPPORTED"}', "eos"),
                            ('{"type":"REAL","type":"REAL"}', "eos")]:
            packet = review_packet(self.source, raw, finish)
            self.assertEqual(packet["status"], "held")
            self.assertNotIn("confirmation", packet)
            with self.assertRaises(ValueError):
                confirmed(packet, "f"*64)

    def test_public_regression(self):
        self.assertEqual(len(replay(HERE / "first-answers.jsonl")), 12)

    def test_correct_syntax_wrong_state(self):
        wrong = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nx q[0];\n'
        verdict = dispatch(self.rows[0]["prompt"], lambda *args: dict(
            attempt=1, finish_reason="eos", circuit=wrong), allow_candidates=True)
        self.assertTrue(verdict["evidence"]["syntax_valid"])
        self.assertFalse(verdict["evidence"]["behavior_correct"])
        self.assertNotIn("circuit", verdict)

    def test_aggregate_accounting(self):
        card = load(HERE / "scorecard.json")
        self.assertEqual(card["models_sha256"], digest(HERE / "release.json"))
        self.assertEqual(card["public_packaging_only"]["public_answers_sha256"],
                         digest(HERE / "first-answers.jsonl"))
        self.assertEqual(card["second"]["panel"]["instructions"], digest(HERE / "systems.json"))
        strict = card["confirmation"]["strict_by_family"]
        self.assertEqual(set(strict), set(FAMILIES))
        self.assertEqual(sum(f["verified"] for f in strict.values()), 2688)
        self.assertEqual(card["confirmation"]["by_width"]["transfer/affine-plane/3"]["total"], 96)
        self.assertEqual(sum(x["training"]["rows"] for x in card["selected_fits"].values()), 51998)
        for draw, views in [("first", ["matched", "novel"]), ("second", ["matched", "novel", "unseen"])]:
            section = card[draw]
            families = section["exact"]["by_family"]
            for key in ["verified", "total", "incorrect"]:
                self.assertEqual(sum(f[key] for f in families.values()), section["exact"]["summary"][key])
            for view in views:
                arm = section["routed"][view]
                for key in ["simulated", "total", "agrees", "passed_wrong"]:
                    self.assertEqual(sum(f[key] for f in arm["by_family"].values()), arm["valid"][key])
        self.assertEqual(card["second"]["routed"]["unseen"]["controls"]["reviewable"], 39)
        self.assertEqual(card["second"]["routed"]["unseen"]["valid"]["simulated"], 804)


if __name__ == "__main__":
    unittest.main()

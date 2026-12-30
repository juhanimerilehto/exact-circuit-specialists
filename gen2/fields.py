"""Strict validation of Qwen fields and formatting of a proposed exact request."""
from decimal import Decimal
from importlib import import_module
import re

from gen2.contracts import FAMILIES
from model.specialist_normalizer import ROUTES, validated
from model.specialist_orchestration_release_boundary import circuit_prompt

EXTRA = dict(zip(("GRAPH", "WEIGHTED", "COMPLEX", "PAIRS", "ONE", "AFFINE", "TWO"), FAMILIES, strict=True))
HOLD = {"UNSUPPORTED", "CLARIFY"}
UNCERTAIN = re.compile(
    r"\b(?:not (?:yet )?(?:chosen|decided|settled|specified)|undecided|unknown|"
    r"ambiguous|unassigned|unspecified|provisional|not sure|wait for|ask (?:me|which))\b",
    re.I,
)
CONFLICT = re.compile(
    r"\b(?:degrees?|python|cirq|qiskit|quil|pauli [xyz]|classical register required)\b|°", re.I
)


def need(condition):
    if not condition:
        raise ValueError("Invalid proposal fields")


def decimal(text, scale):
    need(isinstance(text, str) and re.fullmatch(r"[+-]?[0-9](?:\.[0-9]{1,6})?", text))
    value = Decimal(text) * scale
    need(value == int(value))
    return int(value)


def integer_list(x, n):
    need(type(x) is list and len(x) == n and all(type(i) is int for i in x))
    return tuple(x)


def decode(value):
    """Only supplied fields may be formatted. The source and evaluator are unavailable here."""
    need(isinstance(value, dict) and isinstance(value.get("type"), str))
    code = value["type"]
    if code in ROUTES | HOLD:
        data = validated(value)
        if code in HOLD:
            return dict(decision=code)
        return dict(decision=code, prompt=circuit_prompt(data), fields=data)
    need(code in EXTRA and type(value.get("qubits")) is int)
    n = value["qubits"]
    name = EXTRA[code]
    mod = import_module(FAMILIES[name])
    data = {k: v for k, v in value.items() if k not in ("type", "qubits")}
    if code == "GRAPH":
        need(
            set(data) == {"edges", "negative"}
            and type(data["edges"]) is list
            and type(data["negative"]) is list
        )
        edges = tuple(sorted(tuple(sorted(integer_list(e, 2))) for e in data["edges"]))
        neg = integer_list(data["negative"], len(data["negative"]))
        spec = mod.Graph(edges, tuple(sorted(neg)))
    elif code == "WEIGHTED":
        need(set(data) == {"branches", "k"} and type(data["branches"]) is list and len(data["branches"]) == 2)
        need(
            3 <= n <= 5
            and all(type(x) is str and len(x) == n and re.fullmatch("[01]+", x) for x in data["branches"])
        )
        spec = mod.Spec(n, *(int(x, 2) for x in data["branches"]), data["k"])
    elif code in ("COMPLEX", "ONE"):
        need(set(data) == {"angles"} and type(data["angles"]) is list)
        need(all(type(pair) is list and len(pair) == 2 for pair in data["angles"]))
        scale = 1000 if code == "COMPLEX" else 10
        spec = mod.Spec(tuple(tuple(decimal(a, scale) for a in pair) for pair in data["angles"]))
    elif code == "PAIRS":
        need(set(data) == {"pairs"} and type(data["pairs"]) is list and len(data["pairs"]) == 2)
        groups = []
        for pair in data["pairs"]:
            i, j, t, p = integer_list(pair, 4)
            groups.append((*sorted((i, j)), t, p))
        (a, b, t1, p1), (c, d, t2, p2) = sorted(groups)
        need(sorted((a, b, c, d)) == list(range(4)))
        spec = mod.Spec(b, t1, p1, t2, p2)
    elif code == "AFFINE":
        need(set(data) == {"rules", "abc"} and type(data["rules"]) is list)
        spec = mod.Spec(tuple(mod.RULES.index(r) for r in data["rules"]), *integer_list(data["abc"], 3))
    else:
        need(
            set(data) == {"phases"}
            and type(data["phases"]) is list
            and len(data["phases"]) == n
            and 4 <= n <= 5
        )
        phases = tuple(decimal(v, 100) for v in data["phases"])
        need(phases[0] == 0)
        spec = mod.Spec(phases[1:])
    need(mod.width(spec) == n)
    prompt = mod.render(spec, "exact")
    need(mod.parse(prompt) == spec)
    return dict(decision=name, prompt=prompt, fields=value)


def proposed_target(record):
    """Derive the requested state for verification from proposed fields only."""
    name = record["decision"]
    if name in FAMILIES:
        mod = import_module(FAMILIES[name])
        spec = mod.parse(record["prompt"])
        return mod.width(spec), mod.target(spec)
    from model.real_product_data import targets as real_target
    from model.equatorial_product_data import target as equatorial_target
    from model.entangled_specialist_spec import target as entangled_target

    data = record["fields"]
    need(record["prompt"] == circuit_prompt(data) and name == data["type"])
    n = data["qubits"]
    if name in ("REAL", "EQUATORIAL"):
        return n, (real_target if name == "REAL" else equatorial_target)(data["radians"])
    need(name == "ENTANGLED")
    a, b = data["branches"]
    p = data["phase"]
    return n, entangled_target(dict(n=n, a=a, b=b, phase=f"{p/1e6:.6f}" if type(p) is int else p))


def shadow_verified(record, row):
    """Offline counterfactual. Neither approves the source nor releases a program."""
    from benchmark.capability import assess

    if (
        not record.get("reviewable")
        or row.get("family") != record["decision"]
        or type(row.get("attempt")) is not int
        or row["attempt"] != 1
        or row.get("finish_reason") != "eos"
        or row.get("error")
        or row.get("invalid_encoding")
        or type(row.get("circuit")) is not str
    ):
        return False
    n, z = proposed_target(record)
    return assess(dict(contract="state", spec=dict(n=n)), z, row["circuit"])["correct"]

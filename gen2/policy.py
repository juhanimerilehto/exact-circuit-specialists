"""Select one topic and validate the first typed proposal."""
import json
import re
from gen2.fields import HOLD, decode, need
from model.specialist_normalizer import exact_object


def topic(source):
    """Choose one instruction from notation. No labels, examples from a panel or field values."""
    s = source.casefold()
    if re.search(r"\bgraph\b|\bstabili[sz]er|\bvertices\b", s):
        return "GRAPH"
    if re.search(r"\bxor\b|\bx\s*\*\s*y\b|\baffine\b|π\s*/\s*8", s):
        return "AFFINE"
    if re.search(r"\bweight[ -]*(?:2|two)\b|\b(?:two|2) (?:ones|occupied|set (?:bits|positions))\b", s):
        return "TWO"
    if re.search(r"\bexcitation|\bone set bit|\bremainder|\br\s*\*?\s*(?:cos|sin)\b", s):
        return "ONE"
    if re.search(r"(?:pi|π)\s*/\s*10\b|(?:entangled|independent|two)[ -]pairs?\b", s):
        return "PAIRS"
    if re.search(r"(?:pi|π)\s*/\s*12\b", s):
        return "WEIGHTED"
    if any("1" in bits for bits in re.findall(r"[|∣]([01]{2,})[>⟩]", s)):
        return "ENTANGLED"
    if ("cos" in s and ("exp" in s or "phase" in s)) or re.search(r"\bpolar\b|\bbloch\b", s):
        return "COMPLEX"
    return "PRODUCT"


def by_label(table, count):
    need(type(table) is dict and set(table) == set(map(str, range(count))))
    return [table[str(i)] for i in range(count)]


def proposal(value):
    """Map explicitly labelled model fields to the frozen family schema, with no source access."""
    need(type(value) is dict and type(value.get("type")) is str)
    code = value["type"]
    if code in HOLD | {"REAL", "EQUATORIAL", "GRAPH", "PAIRS"}:
        return decode(value)
    n = value.get("qubits")
    need(type(n) is int and 2 <= n <= 5)
    data = {k: v for k, v in value.items() if k not in ("type", "qubits")}
    if code in {"ENTANGLED", "WEIGHTED"}:
        a, b, v = ("reference", "phased", "phase") if code == "ENTANGLED" else ("cosine", "sine", "k")
        need(set(data) == {a, b, v})
        fields = {"branches": [data[a], data[b]], v: data[v]}
    elif code == "COMPLEX":
        need(set(data) == {"angles"})
        values = by_label(data["angles"], n)
        need(all(type(v) is dict and set(v) == {"t", "p"} for v in values))
        fields = dict(angles=[[v["t"], v["p"]] for v in values])
    elif code == "ONE":
        need(set(data) == {"steps"})
        fields = dict(angles=by_label(data["steps"], n - 1))
    elif code == "AFFINE":
        need(set(data) == {"a", "b", "c", "bits"})
        bits = by_label(data["bits"], n)
        need(bits[:2] == ["x", "y"])
        fields = dict(rules=bits[2:], abc=[data[k] for k in "abc"])
    else:
        need(code == "TWO" and set(data) == {"phases"})
        fields = dict(phases=by_label(data["phases"], n))
    return decode(dict(type=code, qubits=n, **fields))


def interpret(source, raw, finish):
    from gen2.checks import veto

    if finish != "eos":
        return dict(decision="INVALID", reason="incomplete")
    if type(raw) is not str or len(raw) > 1024:
        return dict(decision="INVALID", reason="length")
    try:
        value = json.loads(raw, object_pairs_hook=exact_object)
    except (ValueError, RecursionError):
        return dict(decision="INVALID", reason="json")
    try:
        result = proposal(value)
    except (ValueError, TypeError, OverflowError, RecursionError):
        code = value.get("type") if type(value) is dict else None
        return dict(decision="INVALID", reason="fields", proposed_type=code if type(code) is str else None)
    if result["decision"] in HOLD:
        return result
    reason = veto(source, result, topic(source))
    return dict(result, reviewable=reason is None, reason=reason)

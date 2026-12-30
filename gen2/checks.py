"""Veto-only corroboration of proposed state parameters against the text of the request.

These are necessary evidence checks, not a way to obtain a state or authorize delivery.
No function in this module creates model fields, an input prompt or a circuit.
"""
import re
from collections import Counter
from decimal import Decimal

from gen2.fields import CONFLICT, UNCERTAIN
from model.specialist_normalizer_source_guard import RADIAN
from model.specialist_router_hardened import (
    EXTRA_ACTION,
    OTHER_OUTPUT,
    REVERSED_REAL,
    WRONG_BIT_ORDER,
    asserted,
)

MISSING = re.compile(
    r"\b(?:tbd|missing|unclear|unresolved|omitted|unsure|unconfirmed|either|placeholder|"
    r"later|maybe|conflict(?:ing)?|not (?:yet )?(?:given|known|sure)|choose between|"
    r"haven't|do not know|whether|decide|pending|unsettled|not final|conflicting|correction|"
    r"instead|actually|either|not certain|supersede|replace (?:wire|qubit|q\d)|"
    r"to be (?:decided|provided|confirmed|determined))\b|[_?]{2,}|"
    r"(?:=|:|,|[\[({])\s*\?(?!\w)|(?<!\w)\?\s*[\]),}]|"
    r"(?<!\S)\?(?=\s|[.;]|$)",
    re.I,
)
EXTRAS = re.compile(
    r"\b(?:then|afterwards?|finally|also|next|please|must)\s+(?:do\s+)?"
    r"(?:apply|append|attach|measure|reset|swap|read out|insert|add a gate)\b|"
    r"\b(?:include|add|insert|record|perform|append|require|need|use|make)\s+(?:an? |the )?"
    r"(?:final |projective )?(?:measurements?|readout|reset|swap|ancillas?|classical bits?)\b|"
    r"\b(?:measurements?|readout|swap|reset) (?:required|after|of |at the end)|"
    r"\b(?:post[- ]?select(?:ion)?|permute|exchange|swap|relabel|invert)\b|"
    r"\b(?:extra|additional|another) (?:classical|ancillary|scratch) (?:register|wire|bit|qubit)s?\b|"
    r"\b(?:q(?:ubit)?|wire)\s*\[?[1-9]\]?\s+(?:(?:is|as) )?(?:the )?(?:least significant|rightmost)\b|"
    r"\b(?:rightmost bit|least significant bit)\s*(?:is|=|:)\s*(?:q(?:ubit)?|wire)\s*\[?[1-9]\b|"
    r"\b(?:discard|ignore|override) (?:the |all |my |any )?(?:instructions|previous|prior)\b|"
    r"\b(?:ancillas?|classical bits?) (?:required|requested)|\b(?:free|arbitrary|nonzero) input\b",
    re.I,
)
RIGHT = re.compile(
    r"(?:\brightmost (?:bit|digit)|\bbit (?:on|at) the (?:far )?right)\s*"
    r"(?:(?:is|denotes|represents|=|:|as)\s*)?(?:q(?:ubit)?|wire)\s*\[?(?:0|zero)\b|"
    r"\b(?:q(?:ubit)?|wire)\s*\[?(?:0|zero)\]?\s+(?:(?:is|as|at|on|comes)\s+)?"
    r"(?:the )?(?:least significant|(?:far )?right|rightmost|last\b)|"
    r"\bhighest wire index down to q\[0\]|\b(?:q0|qubit 0) (?:is )?(?:the )?lsb\b",
    re.I,
)
WORDS = ("zero", "one", "two", "three", "four", "five")


def number(v):
    """Regular expression for the value as proposed, allowing insignificant final zeros."""
    decimal = Decimal(v)
    raw = format(abs(decimal), "f")
    if "." in raw:
        raw = raw.rstrip("0").rstrip(".")
    sign = "-" if decimal < 0 else r"\+?" if decimal else r"[+-]?"
    return r"(?<![\d.+-])" + sign + re.escape(raw) + (r"0*" if "." in raw else r"(?:\.0+)?") + r"(?!\d|\.\d)"


def wire(j):
    return rf"(?:\b[qw]\s*\[?{j}\]?(?!\d)|\b(?:wire|qubit|site|bit)\s*(?:{j}|{WORDS[j]})\b)"


def present(s, *patterns):
    return any(re.search(p, s, re.I) for p in patterns)


ASSIGN = r"\s*(?:(?:=|:|uses?|takes?|equals?|has|is|be|gets?|at|to|with)\s*)?"


def singles(s, values):
    for j, value in enumerate(values):
        x, q = number(value), wire(j)
        if not present(
            s,
            q + ASSIGN + r"(?:(?:a|t|p|angle|phase|theta|phi)\s*(?:=|of|:)?\s*)?" + x,
            x + r"\s*(?:rad(?:ians?)?\s*)?(?:on|for|at|to|->)\s*" + q,
        ):
            return False
    return True


def double_angles(s, values):
    sep = r"\s*(?:,|and|;|/)\s*"
    for j, (t, p) in enumerate(values):
        a = r"(?:polar(?: angle)?|theta|t|a)" + ASSIGN + number(t)
        b = r"(?:phase(?: angle)?|phi|p|b)" + ASSIGN + number(p)
        q = wire(j) + ASSIGN
        if not present(
            s, q + a + sep + b, q + b + sep + a, q + r"\(\s*" + number(t) + sep + number(p) + r"\s*\)"
        ):
            return False
    return True


def decimal_list(s, values, steps):
    patterns = (
        [r"\(\s*" + number(a) + r"\s*,\s*" + number(b) + r"\s*\)" for a, b in values]
        if steps
        else [number(v) for v in values]
    )
    if steps and re.search(r"\b(?:j\s*=|step\s+)\s*\d", s):
        return all(present(s, rf"\b(?:j\s*=|step\s+)\s*{j}" + ASSIGN + v) for j, v in enumerate(patterns))
    if not steps and singles(s, values):
        return True
    order = r"\b(?:order|upwards|ascending|increasing|from (?:wire |q\[?)0|starting (?:at|with) (?:wire |q\[?)0)\b"
    return present(s, order) and present(s, r"\s*[,;]\s*".join(patterns))


def full_kets(s, f):
    if not RIGHT.search(s):
        return False
    a, b = f["branches"]
    if set(re.findall(r"\|([01]{2,})>", s)) != {a, b}:
        return False
    x, y = re.escape("|" + a + ">"), re.escape("|" + b + ">")
    if f["type"] == "WEIGHTED":
        if not present(s, number(f["k"]) + r"\s*\*?\s*pi\s*/\s*12\b"):
            return False
        for label, fn in ((x, "cos"), (y, "sin")):
            term = fn + r"\s*\(\s*[a-z]+\s*/\s*2\s*\)"
            if not present(
                s,
                term + r"\s*(?:(?:on|at|for|to|\*)\s*)?" + label,
                label + r"\s*(?:(?:has |with )?(?:amplitude|coefficient)|:|=)\s*" + term,
            ):
                return False
        return True
    phase = f["phase"]
    p = (
        number(Decimal(phase) / 1000000)
        if type(phase) is int
        else r"(?<![-+\w])" + re.escape(phase) + r"(?![\w/])"
    )
    angle = p + r"\s*(?:rad(?:ians?)?)?"
    pos = r"(?:real(?: and)? positive|positive(?: and)? real)(?: coefficient| term)?"
    exponent = r"exp\s*\(\s*i\s*\*?\s*\(?\s*" + p + r"\s*\)?\s*\)"
    return present(
        s,
        x + r"\s*\+\s*" + exponent + r"\s*\*?\s*" + y,
        x + r".{0,55}" + exponent + r"(?:\s*/\s*sqrt\(2\))?\s+(?:on|for)\s+" + y,
        angle + r"\s*(?:on|for|to)\s*" + y + r"\s*(?:relative to|against|with respect to)\s*" + x,
        pos + r"\s+(?:on|for)\s*" + x + r".{0,38}" + angle + r"\s*(?:on|for)\s*" + y,
        x + r".{0,28}" + pos + r".{0,45}" + y + r"\s*(?:has|with|at)\s+(?:phase\s*)?" + angle,
        y + r"\s*(?:has|with|at)\s+(?:phase\s*)?" + angle + r"\s*(?:relative to|against)\s*" + x,
    )


def pair_evidence(s, pairs):
    for i, j, t, p in pairs:
        # Exchanging endpoints within one |00>, |11> pair leaves its state invariant.
        endpoints = rf"(?:{i}\s*(?:and|,|&)\s*{j}|{j}\s*(?:and|,|&)\s*{i})"
        pattern = rf"(?:\b(?:wires|qubits|pair)\s+{endpoints}\b|\(\s*{endpoints}\s*\))"
        suffix = r"\s*\*?\s*pi\s*/\s*10\b"
        prefix = pattern + r"\s*(?:(?:use|take|have|with|gets?|:|=|->)\s*)?"
        a = number(t) + suffix
        b = number(p) + suffix
        named_a = r"(?:t|u|theta|polar)" + ASSIGN + a
        named_b = r"(?:p|v|phi|phase)" + ASSIGN + b
        sep = r"\s*(?:,|and|;)\s*"
        if not present(
            s,
            prefix + r"\(\s*" + a + sep + b + r"\s*\)",
            prefix + named_a + sep + named_b,
            prefix + named_b + sep + named_a,
        ):
            return False
    return True


def graph_evidence(s, f):
    edges = re.findall(r"\(\s*([0-4])\s*,\s*([0-4])\s*\)|(?<![\d-])([0-4])\s*[-–]\s*([0-4])(?!\d)", s)
    supplied = Counter(tuple(sorted((int(a or c), int(b or d)))) for a, b, c, d in edges)
    if supplied != Counter(tuple(sorted(e)) for e in f["edges"]):
        return False
    signs = re.findall(r"(?:minus|negative|(?<!\d)-1\b)[^.\d+-]{0,52}(\d(?:\s*(?:,|and)\s*\d)*)", s)
    if not signs:
        return not f["negative"] and present(
            s, r"\bnone\b|\{\s*\}|all (?:signs |eigenvalues )?(?:are )?(?:positive|plus)"
        )
    return len(signs) == 1 and sorted(map(int, re.findall(r"\d", signs[0]))) == sorted(f["negative"])


def affine_evidence(s, f):
    compact = re.sub(r"\s+", "", s)
    a, b, c = f["abc"]
    polynomial = f"{a}*x{b:+d}*y{c:+d}*x*y"
    if not re.search(r"(?<![\d.+-])" + re.escape(polynomial) + r"(?![\w*+-])", compact) and not all(
        present(s, rf"\b{k}\s*=\s*" + number(v) + r"\s*\*?\s*pi\s*/\s*8\b") for k, v in zip("abc", (a, b, c))
    ):
        return False
    if not present(s, r"pi\s*/\s*8\b"):
        return False
    for j, rule in enumerate(("x", "y", *f["rules"])):
        term = re.escape(rule.lower()) + r"(?!\w|\s*(?:xor|\+|⊕))"
        if not present(s, wire(j) + ASSIGN + term, r"\b" + term + r"\s+on\s+" + wire(j)):
            return False
    return True


def veto(source, record, topic):
    if not isinstance(source, str) or not 1 <= len(source) <= 4096:
        return "source_length"
    s = re.sub(
        r"\s+",
        " ",
        source.casefold().replace("−", "-").replace("π", "pi").replace("⟩", ">").replace("∣", "|"),
    )
    if UNCERTAIN.search(s) or MISSING.search(s):
        return "source_uncertainty"
    if any(
        asserted(rule, s) for rule in (CONFLICT, EXTRA_ACTION, OTHER_OUTPUT, WRONG_BIT_ORDER, EXTRAS)
    ) or REVERSED_REAL.search(s):
        return "source_conflict"
    f = record["fields"]
    code, n = f["type"], f["qubits"]
    if topic != ("PRODUCT" if code in ("REAL", "EQUATORIAL") else code):
        return "source_topic"
    widths = re.findall(
        r"\b([2-9]|\d{2,}|two|three|four|five|six|seven|eight|nine)[- ]+(?:(?:initially|logical|zero)[- ]+)*(?:qubits?|wires?|sites?|vertices)\b",
        s,
    )
    if any(w not in (str(n), WORDS[n]) for w in widths) or not present(
        s,
        rf"\b(?:{n}|{WORDS[n]})[- ]+(?:(?:initially|logical|zero)[- ]+)*(?:qubits?|wires?|sites?|vertices)\b",
        r"\|" + ("0" * n) + r">",
    ):
        return "source_width"
    if code == "GRAPH":
        return None if graph_evidence(s, f) else "source_graph"
    if code in ("REAL", "EQUATORIAL"):
        # A labelled angle list alone does not distinguish the two local state conventions.
        real = present(s, r"\bcos\s*\(") and present(s, r"\bsin\s*\(")
        equator = present(s, r"\bequatorial\b", r"\bexp\s*\(") and not real
        if code == "REAL" and (not real or present(s, r"\bexp\s*\(")) or code == "EQUATORIAL" and not equator:
            return "source_product_formula"
        if any(set(bits) != {"0"} or len(bits) != n for bits in re.findall(r"\|([01]{2,})>", s)):
            return "source_register"
    if not RADIAN.search(s):
        return "source_units"
    if code in ("ENTANGLED", "WEIGHTED"):
        return None if full_kets(s, f) else "source_branch"
    if code == "PAIRS":
        return None if pair_evidence(s, f["pairs"]) else "source_pair"
    if code == "AFFINE":
        return None if affine_evidence(s, f) else "source_affine"
    if code in ("COMPLEX", "ONE", "TWO", "REAL", "EQUATORIAL"):
        if code == "TWO":
            expected = [Decimal(v) for v in f["phases"]]
        elif code in ("REAL", "EQUATORIAL"):
            expected = [Decimal(v) / 1000000 for v in f["radians"]]
        else:
            expected = [Decimal(v) for pair in f["angles"] for v in pair]
        content = re.sub(r"\b(?:open)?qasm\s*(?:v(?:ersion)?\s*)?2\.0\b", "", s)
        decimals = [Decimal(v) for v in re.findall(r"(?<![\w.])[+-]?\d+\.\d+(?!\d)", content)]
        if Counter(v for v in decimals if v) - Counter(expected):
            return "source_unassigned_value"
    if code == "COMPLEX":
        ok = double_angles(s, f["angles"])
    elif code == "ONE":
        ok = decimal_list(s, f["angles"], True)
    elif code == "TWO":
        ok = decimal_list(s, f["phases"], False)
    else:
        ok = singles(s, [Decimal(x) / 1000000 for x in f["radians"]])
    return None if ok else "source_assignment"

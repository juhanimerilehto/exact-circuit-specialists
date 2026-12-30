"""Final review-only revision. No value repair and no automatic forwarding."""
from decimal import Decimal
import re
from gen2 import policy as original
from gen2.checks import RIGHT, number, present

PENDING = re.compile(
    r"\b(?:draft|tentative(?:ly)?|undetermined|unverified|unsettled|uncertain|undecided|"
    r"approximate(?:ly)?|awaiting|still deciding|not (?:yet )?(?:final|fixed|confirmed|decided)|"
    r"have(?:n't| not) (?:yet )?(?:settled|decided|confirmed)|(?:cannot|can['’]t) (?:yet )?"
    r"(?:say|confirm|specify|tell)|may (?:have|need to)|need to check|to be checked|"
    r"(?:numbered|indexed|assigned) (?:backwards|in reverse))\b"
)
BEYOND = re.compile(
    r"\b(?:conditional on|enable qubit|additional circuit|second (?:program|circuit)|"
    r"inverse (?:program|operation|circuit)|all[- ]ones (?:state|input)|"
    r"(?:initial|input) (?:register|state) (?:is|of) \|[01]*1[01]*>|"
    r"measured into|measure(?:d)? (?:the |each |every |all )?(?:result|outputs?|wires?|qubits?)|"
    r"store (?:the )?(?:measurement|outcome|result)|"
    r"reverse (?:the )?(?:assignment|numbering|ordering|wire order))\b"
)


def ordered(s, fields):
    """Only ranges with an explicit direction, a full list and no competing assignment."""
    n = fields["qubits"]
    wire = r"(?:q(?:ubits?)?|wires?|sites?)\s*\[?"
    forward = (
        rf"\b(?:from\s+)?{wire}0\]?\s*(?:to|through|thru|\.\.|->)\s*(?:{wire})?{n-1}\]?(?!\d)"
        rf"|\b(?:from|starting (?:at|with))\s+{wire}0\]?\s+(?:upwards?|onwards?|up|first)\b"
        r"|\b(?:ascending|increasing) (?:qubit|wire|site|index) order\b"
    )
    if not present(s, forward) or present(
        s, r"\b(?:reverse|backwards|downwards|descending|decreasing|last first)\b"
    ):
        return False
    if present(s, rf"\b{wire}\d\]?\s*(?:=|:|uses|gets|takes|has)\s*[(+.\d-]"):
        return False
    sep = r"\s*[,;]\s*"
    if fields["type"] == "COMPLEX":
        if not present(s, r"\(\s*(?:theta|t|polar)\s*,\s*(?:phi|p|phase)\s*\)"):
            return False
        if present(s, r"\(\s*(?:phi|p|phase)\s*,\s*(?:theta|t|polar)\s*\)"):
            return False
        values = [r"\(\s*" + number(a) + sep + number(b) + r"\s*\)" for a, b in fields["angles"]]
    else:
        values = [number(Decimal(v) / 1000000) for v in fields["radians"]]
    listing = sep.join(values)
    return present(s, r"\[\s*" + listing + r"\s*\]", r"[:=]\s*" + listing + r"\s*(?:[.]|$|\n)")


def relative(s, fields):
    """Require the proposed phase on exactly the proposed ket and an explicit reference."""
    if not RIGHT.search(s):
        return False
    a, b = fields["branches"]
    if set(re.findall(r"\|([01]{2,})>", s)) != {a, b}:
        return False
    ref, phased = re.escape("|" + a + ">"), re.escape("|" + b + ">")
    phase = fields["phase"]
    p = (
        number(Decimal(phase) / 1000000)
        if type(phase) is int
        else r"(?<![\w+\-])" + re.escape(phase) + r"(?![\w/])"
    )
    exp = r"exp\s*\(\s*i\s*\*?\s*\(?\s*" + p + r"\s*\)?\s*\)"
    attach = (
        phased
        + r"\s+(?:(?:has|gets|with|carries|takes)\s+)?(?:an?\s+)?(?:relative\s+)?phase\s*(?:of|=|:)?\s*"
    )
    clause = (
        attach + p + r"\s*(?:rad(?:ians?)?)?\s+(?:relative to|against|with respect to|compared to)\s*" + ref
    )
    return present(s, clause, exp + r"\s*\*?\s*" + phased + r"\s*\+\s*" + ref)


def interpret(source, raw, finish):
    record = original.interpret(source, raw, finish)
    if "prompt" not in record:
        return record
    s = re.sub(
        r"\s+",
        " ",
        source.casefold().replace("−", "-").replace("π", "pi").replace("⟩", ">").replace("∣", "|"),
    )
    reason = record.get("reason")
    fields = record["fields"]
    if PENDING.search(s):
        reason = "source_pending"
    elif BEYOND.search(s):
        reason = "source_extra_operation"
    elif reason == "source_assignment" and fields["type"] in ("REAL", "EQUATORIAL", "COMPLEX"):
        if ordered(s, fields):
            reason = None
    elif reason == "source_branch" and fields["type"] == "ENTANGLED":
        if relative(s, fields):
            reason = None
    return dict(record, reviewable=reason is None, reason=reason)

"""Generation 2 preview around the unchanged v1 exact router. No model selection by score."""
from importlib import import_module

from benchmark.capability import assess
from gen2.contracts import FAMILIES
from model.specialist_orchestration_release_boundary import admit
from model.specialist_orchestration_verified_output import verify_first_circuit


def route(source):
    """Return one family and its prompt, or abstain on ambiguous/unsupported input."""
    if not isinstance(source, str) or not 1 <= len(source) <= 4096:
        return None
    choices = []
    original, = admit([dict(id="request", prompt=source)], [])
    if original["forwarded"]:
        choices.append((original["decision"], original["prompt"]))
    for name, module in FAMILIES.items():
        try:
            import_module(module).parse(source)
        except ValueError:
            continue
        choices.append((name, source))
    return choices[0] if len(choices) == 1 else None


def dispatch(source, infer, *, allow_candidates=False):
    """infer(family, prompt) supplies exactly one raw response with its stop reason."""
    request = route(source)
    if request is None:
        return dict(status="request_outside_verified_contract")
    name, prompt = request
    if name in FAMILIES and not allow_candidates:
        return dict(status="candidate_only", family=name)
    row = infer(name, prompt)
    if (not isinstance(row, dict) or type(row.get("attempt")) is not int
            or row["attempt"] != 1 or not isinstance(row.get("circuit"), str)):
        return dict(status="invalid_response", family=name)
    raw = row["circuit"]
    if row.get("finish_reason") != "eos" or row.get("error") or row.get("invalid_encoding"):
        return dict(status="incomplete_first_response", family=name)
    if name not in FAMILIES:
        return dict(family=name, **verify_first_circuit(source, raw, "eos"))
    family = import_module(FAMILIES[name])
    spec = family.parse(source)
    verdict = assess(dict(contract="state", spec=dict(n=family.width(spec))), family.target(spec), raw)
    if verdict["correct"]:
        return dict(status="verified", family=name, circuit=raw, evidence=verdict)
    return dict(status="first_circuit_failed_verification", family=name, evidence=verdict)

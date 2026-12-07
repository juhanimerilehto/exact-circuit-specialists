"""Optional interactive review before dispatching a normalized request."""

import hashlib
import hmac
import json

from model.specialist_router_hardened import hardened_dispatch


def reviewed_dispatch(requests, outputs, approvals=None):
    """Bind each approval to the exact original request and specialist prompt.

    The application collects approvals from the user and supplies a mapping of
    request ID to review ID. Router output cannot supply an approval.
    """
    approvals = {} if approvals is None else approvals
    results = []
    for source, row in zip(requests, hardened_dispatch(requests, outputs), strict=True):
        if not row['forwarded']:
            results.append(row)
            continue
        proposal = dict(request_id=row['id'], original_request=source['prompt'],
                        specialist=row['decision'], specialist_prompt=row['prompt'])
        encoded = json.dumps(proposal, sort_keys=True, ensure_ascii=False).encode('utf-8')
        review_id = hashlib.sha256(encoded).hexdigest()
        approval = approvals.get(row['id'])
        if isinstance(approval, str) and approval.isascii() and hmac.compare_digest(approval, review_id):
            results.append(dict(row, review_id=review_id))
            continue
        results.append(dict(id=row['id'], model_decision=row['model_decision'],
                            decision='AWAITING_CONFIRMATION', forwarded=False,
                            original_prompt_sha256=row['original_prompt_sha256'],
                            review_id=review_id, proposal=proposal,
                            message='Review the original request and the proposed specialist prompt before generation.'))
    return results

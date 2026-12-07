"""Verify an automatic first circuit against the state specified by the source."""

from model.specialist_orchestration_release_boundary import automatic_spec


def verify_first_circuit(source, raw, finish_reason, invalid_encoding=False):
    """Return original bytes as text on success or a structured error on failure."""
    spec=automatic_spec(source)
    if spec is None:
        return {'status':'request_outside_verified_contract'}
    if finish_reason!='eos' or invalid_encoding:
        return {'status':'incomplete_first_response'}
    family,fields=spec
    if family=='REAL':
        from model.real_product_data import targets
        expected=targets(fields['values'])
    elif family=='EQUATORIAL':
        from model.equatorial_product_data import target
        expected=target(fields['values'])
    else:
        from model.entangled_specialist_spec import target
        expected=target(fields)
    from benchmark.capability import assess

    task=dict(contract='state',spec=dict(n=fields['n'],classical=0,mapping=[]))
    result=assess(task,expected,raw)
    if result['correct']:
        return dict(status='verified',circuit=raw,evidence=result)
    return dict(status='first_circuit_failed_verification',evidence=result)

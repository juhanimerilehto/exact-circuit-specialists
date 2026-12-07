"""Adapt an evaluator metadata field; never change a prediction or a threshold."""
from model.scratch_semantic_run import decision as frozen_decision


def decision(scores,clean,parent_goal=0):
    wording=scores['wording']
    if 'by' not in wording:raise ValueError('Actual practical scorer schema requires by')
    # Original controller expected this name. This is a shallow metadata alias,
    # leaving every saved case, raw answer and prospective threshold unchanged.
    compatible=dict(scores,wording=dict(wording,breakdowns=wording['by']))
    return frozen_decision(compatible,clean,parent_goal)

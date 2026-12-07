"""Independent seq2seq rows with right padding and equal-example CE weighting."""
def tensors(examples,pad_id,device):
    import torch
    if not examples:raise ValueError('An explicit nonempty microbatch is required')
    source_max=max(len(x) for x,y in examples);target_max=max(len(y) for x,y in examples)
    if not source_max or not target_max or any(not x or not y for x,y in examples):
        raise ValueError('Every row needs its own request and full circuit labels')
    # Construct on the host first, then transfer each whole tensor once.
    inputs=torch.tensor([list(x)+[pad_id]*(source_max-len(x)) for x,y in examples],dtype=torch.long,device=device)
    mask=torch.tensor([[1]*len(x)+[0]*(source_max-len(x)) for x,y in examples],dtype=torch.long,device=device)
    labels=torch.tensor([list(y)+[-100]*(target_max-len(y)) for x,y in examples],dtype=torch.long,device=device)
    return inputs,mask,labels


def equal_example_loss(logits,labels):
    import torch.nn.functional as F
    # T5 logits already align with unshifted labels; no additional token shift.
    if logits.shape[:2]!=labels.shape:raise ValueError('Logits and labels do not align')
    valid=labels!=-100;counts=valid.sum(dim=1)
    if not counts.bool().all():raise ValueError('No circuit labels in a row')
    per_token=F.cross_entropy(logits.float().transpose(1,2),labels,ignore_index=-100,reduction='none')
    return (per_token.sum(dim=1)/counts).mean()

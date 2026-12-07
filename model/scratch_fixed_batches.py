"""Fixed-shape causal training tensors; real tokens and label weights unchanged."""


def tensors(examples,pad_id,device,padded_length=896):
    import torch
    if not examples or any(not x or len(x)!=len(y) or len(x)>padded_length for x,y in examples):
        raise ValueError('Complete aligned examples within the fixed padded length required')
    inputs=torch.tensor([list(x)+[pad_id]*(padded_length-len(x)) for x,y in examples],dtype=torch.long,device=device)
    mask=torch.tensor([[1]*len(x)+[0]*(padded_length-len(x)) for x,y in examples],dtype=torch.long,device=device)
    labels=torch.tensor([list(y)+[-100]*(padded_length-len(y)) for x,y in examples],dtype=torch.long,device=device)
    return inputs,mask,labels

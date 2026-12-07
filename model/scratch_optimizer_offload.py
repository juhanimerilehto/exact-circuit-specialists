"""Move optimizer tensors only for a monitoring window; restore exact devices."""
import gc

from model.scratch_semantic_qualification import preserved_evaluation


def to_cpu(optimizer):
    import torch
    moved=[];nbytes=0
    for parameter,state in optimizer.state.items():
        for key in tuple(state):
            value=state[key]
            if isinstance(value,torch.Tensor) and value.device.type=='cuda':
                moved.append((parameter,key,value.device));nbytes+=value.numel()*value.element_size()
                state[key]=value.to('cpu')
    return moved,nbytes


def restore(optimizer,moved):
    for parameter,key,device in moved:
        optimizer.state[parameter][key]=optimizer.state[parameter][key].to(device)


def offloaded_evaluation(model,optimizer,function,*,check=lambda:None,record=lambda x:None):
    import torch
    def evaluate():
        moved,nbytes=to_cpu(optimizer)
        try:
            gc.collect()
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
            check();record(dict(offloaded_optimizer_bytes=nbytes,tensors=len(moved)))
            return function()
        finally:
            gc.collect()
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
            restore(optimizer,moved)
            check()
    return preserved_evaluation(model,optimizer,evaluate)

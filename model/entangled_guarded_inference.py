"""Native decoder unchanged; reclaim unused allocations at batch boundaries."""
import gc
import json
import os
from model.scratch_bpe import PAD, EOS
from model.scratch_causal_greedy import responses
from model.run_io import save


def write(path,value,new=False):
    if not save(path,value,new=new):raise OSError('Finite native publication failed')


def predict(model,codec,prompts,output,check,state,*,run):
    import torch
    if len({r['id'] for r in prompts})!=len(prompts) or any(set(r)!={'id','prompt'} for r in prompts):raise ValueError('Unique prompt-only inference export')
    model.eval();model.config._attn_implementation='eager';completed=0
    with output.open('x',encoding='utf8') as stream:
        for offset in range(0,len(prompts),4):
            # Infrastructure amendment only: no tensor/model/RNG/input changes.
            gc.collect();torch.cuda.empty_cache()
            check();batch=prompts[offset:offset+4];native=[codec.encode_prompt(r['prompt']) for r in batch];width=max(map(len,native))
            padded=[[PAD]*(width-len(x))+x for x in native];masks=[[0]*(width-len(x))+[1]*len(x) for x in native]
            x=torch.tensor(padded,device='cuda');mask=torch.tensor(masks,device='cuda');histories=[[] for _ in batch];persisted=[];began=__import__('time').time()
            state['real_model_calls']+=len(batch);write(run/'run.json',state)
            try:
                with torch.inference_mode():
                    for index,ended in responses(model,x,mask,eos=EOS,pad=PAD,outputs=histories,check=check,max_tokens=4096):
                        raw,invalid,decoded=codec.decode_answer(histories[index])
                        if ended!=decoded:raise ValueError('Native termination evidence differs')
                        row=dict(id=batch[index]['id'],circuit=raw,attempt=1,input_ids=native[index],model_input_ids=padded[index],attention_mask=masks[index],batch_case_ids=[r['id'] for r in batch],output_ids=histories[index],finish_reason='eos' if ended else 'token_budget',seconds=__import__('time').time()-began)
                        if invalid:row['invalid_encoding']=invalid
                        stream.write(json.dumps(row)+'\n');stream.flush();os.fsync(stream.fileno());persisted.append(row['id']);completed+=1
            except BaseException:
                write(output.with_suffix('.interrupted.json'),dict(ids=[r['id'] for r in batch],input_ids=native,model_input_ids=padded,attention_mask=masks,output_ids=histories,persisted_ids=persisted),new=True);raise
            del x,mask;write(run/'run.json',state)
    if completed!=len(prompts):raise ValueError('Incomplete first responses')

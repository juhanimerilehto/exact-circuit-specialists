"""Retain complete model texts and IDs; keep provenance in the frozen source file."""
import hashlib
import json


def load_texts(path, *, expected_rows, expected_sha256, check=lambda:None):
    byid={};digest=hashlib.sha256()
    with open(path,'rb') as stream:
        for index,line in enumerate(stream):
            if index%1000==0:check()
            digest.update(line);row=json.loads(line)
            ident,prompt,reference=(row.get(key) for key in ('id','prompt','reference'))
            if not all(isinstance(value,str) and value.strip() for value in (ident,prompt,reference)):
                raise ValueError('Complete ID/prompt/reference strings required; never filter')
            if ident in byid:raise ValueError('Duplicate source ID; never silently deduplicate')
            byid[ident]=dict(prompt=prompt,reference=reference)
    check()
    if len(byid)!=expected_rows:raise ValueError('Exact admitted row count differs')
    if digest.hexdigest()!=expected_sha256:raise ValueError('Exact admitted source bytes differ')
    return byid

"""Strict native byte-BPE transport; no circuit extraction or semantic repair."""
import hashlib
from pathlib import Path
from tokenizers import Tokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

SPECIAL=('<|qcm_bos|>','<|qcm_sep|>','<|qcm_eos|>','<|qcm_pad|>')
BOS,SEP,EOS,PAD=range(4)


class Codec:
    def __init__(self,path,expected_sha256,encoder_limit=3072,decoder_limit=4096):
        raw=Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected_sha256:
            raise ValueError('Tokenizer asset differs from pinned bytes')
        self.tokenizer=Tokenizer.from_str(raw.decode('utf8'))
        if any(self.tokenizer.token_to_id(t)!=i for i,t in enumerate(SPECIAL)):
            raise ValueError('Unexpected native control IDs')
        self.vocab_size=self.tokenizer.get_vocab_size()
        if set(self.tokenizer.get_vocab().values())!=set(range(self.vocab_size)):
            raise ValueError('Vocabulary IDs must be contiguous')
        inverse={v:k for k,v in bytes_to_unicode().items()}
        self.byte_pieces=[None]*4+[bytes(inverse[c] for c in self.tokenizer.id_to_token(i)) for i in range(4,self.vocab_size)]
        self.encoder_limit,self.decoder_limit=encoder_limit,decoder_limit

    def text_ids(self,text):
        if not isinstance(text,str) or not text.strip():
            raise ValueError('Nonempty exact text required')
        ids=self.tokenizer.encode(text,add_special_tokens=False).ids
        if any(t<4 for t in ids):raise ValueError('Reserved native token in text')
        return ids

    def encode_prompt(self,prompt):
        ids=[BOS,*self.text_ids(prompt),SEP]
        if len(ids)>self.encoder_limit:raise ValueError('Encoder context exceeded; no truncation')
        return ids

    def encode_example(self,prompt,circuit):
        labels=[*self.text_ids(circuit),EOS]
        if len(labels)>self.decoder_limit:raise ValueError('Complete target exceeds decoder context; no truncation')
        return self.encode_prompt(prompt),labels

    def decode_answer(self,ids):
        ids=list(ids);ended=bool(ids and ids[-1]==EOS)
        if ended:ids.pop()
        if any(type(t) is not int or not 4<=t<self.vocab_size for t in ids):
            return '', 'non-byte-token', ended
        raw=b''.join(self.byte_pieces[t] for t in ids)
        try:return raw.decode('utf8',errors='strict'),None,ended
        except UnicodeDecodeError:return '', 'invalid-utf8', ended

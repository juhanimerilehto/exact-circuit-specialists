"""Random 124M causal decoder; complete circuit tokens remain model choices."""
from .scratch_bpe import BOS, EOS, PAD

PARAMETERS = 124428416
CONTEXT = 8192


def configuration(**overrides):
    from transformers import GPT2Config
    values = dict(vocab_size=1497, n_positions=CONTEXT, n_ctx=CONTEXT,
                  n_embd=896, n_layer=12, n_head=14, n_inner=3584,
                  activation_function='gelu_new', resid_pdrop=0., embd_pdrop=0.,
                  attn_pdrop=0., layer_norm_epsilon=1e-5, initializer_range=.02,
                  bos_token_id=BOS, eos_token_id=EOS, pad_token_id=PAD,
                  tie_word_embeddings=True, use_cache=True)
    values.update(overrides)
    config = GPT2Config(**values)
    config._attn_implementation = 'sdpa'
    return config


def new_model(seed=1401):
    import torch
    from transformers import GPT2LMHeadModel
    torch.manual_seed(seed)
    # Constructor only: no pretrained weights, hub lookup or download.
    model = GPT2LMHeadModel(configuration())
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError('Declared 124M architecture differs')
    return model


def training_example(codec, prompt, circuit, context=CONTEXT):
    prefix, target = codec.encode_example(prompt, circuit)
    if len(prefix) + len(target) > context:
        raise ValueError('Complete causal example exceeds context; no truncation')
    return prefix + target, [-100] * len(prefix) + target


def causal_loss(logits, labels):
    from .scratch_batches import equal_example_loss
    # The final prompt separator predicts the first complete-circuit token.
    return equal_example_loss(logits[:, :-1], labels[:, 1:])

"""Independent left-padded causal greedy answers, preserving every native token."""


def responses(model, inputs, mask, *, eos, pad, outputs, check, max_tokens=4096):
    import torch
    if max_tokens < 1 or len(outputs) != inputs.shape[0] or any(outputs):
        raise ValueError('Fresh bounded output histories required')
    if mask.shape != inputs.shape or not (mask[:, -1] == 1).all():
        raise ValueError('Every left-padded row must end in its prompt separator')
    if not ((mask == 0) | (mask == 1)).all() or not (mask[:, 1:] >= mask[:, :-1]).all():
        raise ValueError('Independent left padding is required')
    if inputs.shape[1] + max_tokens > model.config.n_positions:
        raise ValueError('Native prompt plus full output budget exceeds context')
    count = len(outputs)
    active = [True] * count
    lengths = mask.sum(-1)
    positions = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)
    current = inputs
    past = None
    for step in range(max_tokens):
        if step % 16 == 0:
            check()
        result = model(input_ids=current, attention_mask=mask, position_ids=positions,
                       past_key_values=past, use_cache=True)
        tokens = result.logits[:, -1].argmax(-1).tolist()
        finished = []
        for index, token in enumerate(tokens):
            if active[index]:
                outputs[index].append(token)
                if token == eos or step == max_tokens - 1:
                    active[index] = False
                    finished.append((index, token == eos))
        # Persist all active rows' tokens before yielding any completed answer.
        for index, ended in finished:
            yield index, ended
        if not any(active):
            return
        past = result.past_key_values
        current = torch.tensor([[tokens[i] if active[i] else pad] for i in range(count)],
                               device=inputs.device)
        mask = torch.cat((mask, torch.tensor(active, device=inputs.device)[:, None]), dim=1)
        positions = (lengths + step)[:, None]

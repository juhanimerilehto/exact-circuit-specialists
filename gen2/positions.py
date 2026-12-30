"""The two non-default position conventions from the selected fits."""
from model.scratch_bpe import SEP

CONTEXT, CAP = 512, 256


def digit_positions(ids, digits, size=None):
    """Reserve five positions for runs of 3-5 binary digits. Never change a token."""
    end = ids.index(SEP)
    size = len(ids) if size is None else size
    result, gap, i = [], 0, 0
    while i < end:
        j = i
        while j < end and ids[j] in digits:
            j += 1
        if 3 <= j-i <= 5:
            gap += 5-(j-i)
        j = max(j, i+1)
        result.extend(range(i+gap, j+gap))
        i = j
    result.extend(range(end+gap, size+gap))
    if result[-1] >= CONTEXT:
        raise ValueError("Position overflow")
    return result


def field_positions(ids, marker, period, size=None, fixed_suffix=False, newline=None):
    """Space repeated q[... assignments evenly. Never inspect a value or a gate."""
    end = ids.index(SEP)
    size = len(ids) if size is None else size
    fields = [i for i in range(end) if ids[i:i+len(marker)] == marker]
    stop = ids.index(period, fields[-1], end) if fields else end
    result = list(range(fields[0] if fields else end))
    for k, (left, right) in enumerate(zip(fields, fields[1:] + [stop])):
        start = 90 + 18*k
        if result[-1] >= start or right-left > 18:
            raise ValueError("Field exceeds reserved position interval")
        result.extend(range(start, start+right-left))
    suffix = (180 if fixed_suffix else start+18) if fields else end
    if suffix <= result[-1]:
        raise ValueError("Overlapping assignment intervals")
    result.extend(range(suffix, suffix+size-stop))
    # A short generated line occupies ten positions. Use only *past* tokens,
    # even under teacher forcing. Reserve 48 indices for the full decode cap.
    if newline is not None:
        column = skipped = 0
        for i in range(end+1, size):
            result[i] += skipped
            column += 1
            if i < len(ids) and ids[i] == newline:
                skipped = min(48, skipped + max(0, 10-column))
                column = 0
    if len(result) != size or result[-1] >= CONTEXT:
        raise ValueError("Field position overflow")
    return result


def positioner(codec, plan):
    from functools import partial
    if plan.get("align_fields", False):
        dot, = codec.text_ids(".")
        newline = None
        if plan.get("line_positions"):
            newline, = codec.tokenizer.encode("\n", add_special_tokens=False).ids
        return partial(field_positions, marker=codec.text_ids(" q["), period=dot,
                       fixed_suffix=plan.get("fixed_suffix", False), newline=newline)
    if plan.get("align_digits", False):
        digits = set(codec.text_ids("01"))
        if len(digits) != 2 or codec.text_ids("01") != codec.text_ids("0") + codec.text_ids("1"):
            raise ValueError("Digit tokenization changed")
        return partial(digit_positions, digits=digits)
    return None


class AlignedPrompt:
    """Supply the training position scheme to cached inference with left padding."""
    def __init__(self, model, positions, lengths, newline=None):
        self.model = model
        self.config = model.config
        self.positions = positions
        self.gaps = positions[:, -1:] + 1 - lengths[:, None]
        self.newline = newline
        self.column = self.gaps * 0
        self.extra = self.gaps * 0
        if (positions[:, -1] + CAP + (48 if newline is not None else 0) >= CONTEXT).any():
            raise ValueError("Prompt plus full generation budget exceeds aligned context")

    def __call__(self, *, position_ids, past_key_values, **kwargs):
        ids = self.positions if past_key_values is None else position_ids + self.gaps
        if self.newline is not None and past_key_values is not None:
            ids = ids + self.extra
            self.column = self.column + 1
            ended = kwargs["input_ids"] == self.newline
            self.extra = (self.extra + ended * (10-self.column).clamp(min=0)).clamp(max=48)
            self.column = self.column.masked_fill(ended, 0)
        return self.model(position_ids=ids, past_key_values=past_key_values, **kwargs)

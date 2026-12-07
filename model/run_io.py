"""Bounded Windows status publication; never modify model answers."""
import json
import os
from pathlib import Path
import tempfile
import time


def _dump(stream, obj):
    json.dump(obj, stream, indent=2, allow_nan=False)
    stream.write('\n')
    stream.flush()
    os.fsync(stream.fileno())


def save(path, obj, new=False):
    path = Path(path)
    if new:
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            _dump(stream, obj)
        return True
    # A failed replacement must not poison every subsequent update. Unique
    # temporaries also avoid the stale .tmp that masked the original exception.
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            _dump(stream, obj)
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                if attempt == 5:
                    return False  # status is advisory; durable answers are separate
                time.sleep(.025 * (attempt + 1))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except PermissionError:
            # A scanner may hold our temporary too. Never delete other files.
            pass


def read_status(path, fallback=None):
    path = Path(path)
    for attempt in range(6):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except PermissionError:
            if attempt == 5:
                if fallback is not None:
                    return fallback
                raise
            time.sleep(.025 * (attempt + 1))
    raise AssertionError('unreachable')

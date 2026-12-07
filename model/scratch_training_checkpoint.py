"""Immutable training-state checkpoints; never select using model performance.

The caller declares cadence, update/recovery budgets and deadlines in its plan.
A directory without a manifest is unfinished evidence, not a resumable state.
This module does not launch, retry, delete, repair or extend an experiment.
"""
import hashlib
import json
import os
from pathlib import Path
import random

import torch


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return value


def save_checkpoint(run, model, optimizer, *, step, elapsed, plan_sha, schedule_sha):
    if type(step) is not int or step < 1 or not 0 <= elapsed < float('inf'):
        raise ValueError('A completed positive update and finite elapsed time are required')
    directory = Path(run) / 'recovery-checkpoints' / f'step-{step:08d}'
    directory.mkdir(parents=True, exist_ok=False)
    payload = dict(schema='scratch-training-state-v1', step=step, elapsed=elapsed,
                   plan_sha256=plan_sha, schedule_sha256=schedule_sha,
                   model=_cpu(model.state_dict()), optimizer=_cpu(optimizer.state_dict()),
                   torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                   cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])
    state_file = directory / 'training-state.pt'
    with state_file.open('xb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    manifest = {key: payload[key] for key in
                ('schema', 'step', 'elapsed', 'plan_sha256', 'schedule_sha256')}
    manifest['state_sha256'] = sha(state_file)
    # Commit last. A reboot during either write leaves an ineligible directory.
    pending = directory / 'manifest.pending'
    with pending.open('x', encoding='utf8') as stream:
        json.dump(manifest, stream, allow_nan=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    pending.rename(directory / 'manifest.json')
    return directory


def inspect_checkpoint(directory, *, plan_sha, schedule_sha):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf8'))
    if (manifest['schema'] != 'scratch-training-state-v1'
            or manifest['plan_sha256'] != plan_sha
            or manifest['schedule_sha256'] != schedule_sha
            or type(manifest['step']) is not int or manifest['step'] < 1
            or directory.name != f"step-{manifest['step']:08d}"
            or not 0 <= manifest['elapsed'] < float('inf')):
        raise ValueError('Training-state identity differs')
    if sha(directory / 'training-state.pt') != manifest['state_sha256']:
        raise ValueError('Training-state content hash differs')
    return manifest


def latest_committed(run, *, plan_sha, schedule_sha):
    parent = Path(run) / 'recovery-checkpoints'
    committed = []
    if parent.exists():
        for directory in parent.iterdir():
            if directory.is_dir() and (directory / 'manifest.json').exists():
                receipt = inspect_checkpoint(directory, plan_sha=plan_sha, schedule_sha=schedule_sha)
                committed.append((receipt['step'], directory))
    # Never silently fall back from a corrupt committed state. Partial directories
    # stay untouched and must be disclosed by the separately logged recovery.
    return max(committed, default=(0, None))[1]


def load_checkpoint(directory, model, optimizer, *, plan_sha, schedule_sha):
    manifest = inspect_checkpoint(directory, plan_sha=plan_sha, schedule_sha=schedule_sha)
    payload = torch.load(Path(directory) / 'training-state.pt', map_location='cpu', weights_only=True)
    if any(payload[key] != manifest[key] for key in
           ('schema', 'step', 'elapsed', 'plan_sha256', 'schedule_sha256')):
        raise ValueError('Training-state payload identity differs')
    if payload['cuda_rng'] and (not torch.cuda.is_available()
                               or len(payload['cuda_rng']) != torch.cuda.device_count()):
        raise ValueError('CUDA RNG device count differs')
    model.load_state_dict(payload['model'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    random.setstate(payload['python_rng'])
    torch.set_rng_state(payload['torch_rng'])
    if payload['cuda_rng']:
        torch.cuda.set_rng_state_all(payload['cuda_rng'])
    return manifest

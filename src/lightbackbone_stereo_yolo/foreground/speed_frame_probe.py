"""Isolation and complete-output comparison for the new frame diagnostic."""
from dataclasses import fields, is_dataclass
from pathlib import Path
import math
import torch


def checked_output(root, target):
    root = Path(root).resolve()
    namespace = (root / 'outputs/local-speed-20261204').resolve()
    target = Path(target).resolve()
    if root not in namespace.parents or namespace not in target.parents:
        raise ValueError('a child run in the new task output namespace is required')
    return target


def snapshot(value):
    """Detach without dropping failed instances or geometry; only clocks excluded."""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if is_dataclass(value):
        return {f.name: snapshot(getattr(value, f.name)) for f in fields(value)
                if f.name not in ('arrival_time_s', 'finished_time_s')}
    if isinstance(value, dict):
        return {k: snapshot(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(snapshot(v) for v in value)
    return value


def compare_snapshots(left, right):
    differences = []

    def compare(a, b, path):
        if torch.is_tensor(a) or torch.is_tensor(b):
            if not (torch.is_tensor(a) and torch.is_tensor(b)):
                differences.append(dict(path=path, reason='tensor type'))
            elif a.shape != b.shape or a.dtype != b.dtype:
                differences.append(dict(path=path, reason='shape or dtype',
                    left_shape=list(a.shape), right_shape=list(b.shape)))
            else:
                equal = a == b
                if a.is_floating_point():
                    equal = equal | (torch.isnan(a) & torch.isnan(b))
                if not bool(equal.all()):
                    item = dict(path=path, reason='values', changed=int((~equal).sum()))
                    finite = torch.isfinite(a) & torch.isfinite(b)
                    if a.is_floating_point() and bool(finite.any()):
                        item['max_abs_difference'] = float((a[finite] - b[finite]).abs().max())
                    differences.append(item)
        elif isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                differences.append(dict(path=path, reason='keys'))
            for key in a.keys() & b.keys():
                compare(a[key], b[key], path + '.' + str(key))
        elif isinstance(a, (tuple, list)) and isinstance(b, type(a)):
            if len(a) != len(b):
                differences.append(dict(path=path, reason='length', left=len(a), right=len(b)))
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, path + '[' + str(i) + ']')
        elif type(a) != type(b) or (a != b and not (
                isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))):
            differences.append(dict(path=path, reason='value', left=a, right=b))

    compare(left, right, 'output')
    return dict(exact=not differences, differences=differences)

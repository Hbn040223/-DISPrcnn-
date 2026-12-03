"""B-only write destinations, with symlink/junction resolution before containment."""
from pathlib import Path


def checked_b_output(project_root:Path,output:Path)->Path:
    namespace=(project_root.resolve()/'outputs/foreground-stereo-route-b-20261203').resolve()
    target=output.resolve()
    try:
        relative=target.relative_to(namespace)
    except ValueError:
        raise ValueError('B output must stay in this B checkout namespace') from None
    if not relative.parts:
        raise ValueError('B output requires a distinct run id')
    return target

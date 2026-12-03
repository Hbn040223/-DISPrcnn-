"""Read-only file fingerprint of a protected experiment, written to the caller's output."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def snapshot(root):
    root = Path(root).resolve()
    def git(*args):
        p = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True, encoding='utf-8')
        return p.stdout.strip() if p.returncode == 0 else ''
    tracked = git('ls-files', '-z').split('\0')
    paths = {root / name for name in tracked if name}
    if not git('rev-parse', '--show-toplevel'):
        paths.update(p for p in root.rglob('*') if p.is_file() and '.git' not in p.parts)
    output = root / 'outputs/foreground-stereo-ab-20261202'
    if output.exists():
        paths.update(p for p in output.rglob('*') if p.is_file())
    files = {}
    for path in sorted(paths):
        if path.is_symlink():
            raise RuntimeError('protected source contains symlink: ' + str(path))
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                h.update(chunk)
        files[path.relative_to(root).as_posix()] = {'bytes': path.stat().st_size, 'sha256': h.hexdigest()}
    return dict(root=str(root), head=git('rev-parse', 'HEAD'), status=git('status', '--porcelain'), files=files)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compare', type=Path)
    a = p.parse_args()
    record = snapshot(a.root)
    if a.compare:
        before = json.loads(a.compare.read_text(encoding='utf-8'))
        record['unchanged'] = all(record[k] == before[k] for k in ('head', 'status', 'files'))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in record.items() if k != 'files'}), 'files', len(record['files']))
    if record.get('unchanged') is False:
        raise SystemExit('protected experiment changed')

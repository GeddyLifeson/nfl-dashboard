"""The picks model that was live until 2026-12-23 (34 inputs), read from git so old comparisons can still be rerun."""
import os, subprocess, sys
OLD = 'afc7f33'
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def load():
    """(multifactor, extras) as they were at commit OLD."""
    kept, out = {n: sys.modules.get(n) for n in ('extras', 'multifactor')}, {}
    for name in kept:
        src = subprocess.run(['git', 'show', f'{OLD}:{name}.py'], capture_output=True, text=True, encoding='utf-8', check=True, cwd=ROOT).stdout
        m = sys.modules[name] = type(sys)(name)
        m.__file__ = os.path.join(ROOT, name + '.py')
        exec(compile(src, name + '.py', 'exec'), m.__dict__)
        out[name] = m
    for n, m in kept.items():
        if m:
            sys.modules[n] = m
        else:
            del sys.modules[n]
    return out['multifactor'], out['extras']

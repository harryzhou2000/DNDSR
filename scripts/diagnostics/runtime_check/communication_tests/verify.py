import pathlib
import subprocess
import sys

exe, root = sys.argv[1:]
a = str(pathlib.Path(root) / 'a.cpp')
b = str(pathlib.Path(root) / 'b.cpp')
def run(*args):
    return subprocess.run([exe, *args, a, b, '--', '-std=c++17'], text=True, capture_output=True)
r = run('--fail-on-findings')
assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
assert 'EFFECT ' + b + ':2:' in r.stdout and 'MPI_Allreduce' in r.stdout, r.stdout
assert 'via ' + a + ':5:' in r.stdout, r.stdout
assert 'UNKNOWN ' + a + ':6:' in r.stdout, r.stdout
assert 'implicit destructor: Guard' in r.stdout, r.stdout
r = run('--fail-on-findings', '--root-filter=instance')
assert r.returncode == 1 and 'via ' + a + ':9:' in r.stdout, r.stdout
r = run('--fail-on-findings', '--root-filter=allowed')
assert r.returncode == 0, (r.stdout, r.stderr)
assert 'EFFECT ' not in r.stdout and 'UNKNOWN ' not in r.stdout, r.stdout
r = run()
assert r.returncode == 0, (r.stdout, r.stderr)
types = str(pathlib.Path(root) / 'types.cpp')
impl = str(pathlib.Path(root) / 'types_impl.cpp')
def types_run(*args):
    return subprocess.run([exe, '--annotated-only', *args, types, impl, '--', '-std=c++17'], text=True, capture_output=True)
for root_name, line, expected in [
    ('communicator', 11, 'distributed capability'),
    ('result', 6, 'member pending'),
    ('Operator::run', 13, 'operator member pending'),
    ('callbacks', 14, 'callback type'),
    ('lambda', 15, 'lambda callback'),
    ('dynamic', 16, 'virtual dispatch'),
    ('drain', 17, 'engine-wide drain'),
    ('temporary', 19, 'temporary destructor'),
]:
    r = types_run('--fail-on-findings', '--root-filter=' + root_name)
    assert r.returncode == 1 and expected in r.stdout, (root_name, r.returncode, r.stdout, r.stderr)
    assert types + ':' + str(line) + ':' in r.stdout, (root_name, r.stdout)
    if root_name == 'temporary':
        assert 'EFFECT ' + impl + ':4:' in r.stdout, r.stdout
r = types_run('--fail-on-findings', '--root-filter=good')
assert r.returncode == 0, (r.stdout, r.stderr)
r = types_run('--fail-on-findings', '--root-filter=no_such_root')
assert r.returncode == 2 and 'No local roots matched' in r.stderr, (r.stdout, r.stderr)
r = types_run('--fail-on-findings', '--root-filter=gpu')
assert r.returncode == 1 and 'distributed capability' in r.stdout, r.stdout
assert types + ':25:' in r.stdout and types + ':24:' in r.stdout, r.stdout
r = types_run('--fail-on-findings', '--root-filter=local_gpu_reduce')
assert r.returncode == 0, (r.stdout, r.stderr)
for root_name, line, expected in [
    ('batch', 35, 'TransferBatch'),
    ('reduction', 36, 'GlobalReductionBinding'),
    ('engine_parameter', 37, 'EagerEngine'),
    ('engine_lock', 38, 'runtime progress/capability'),
    ('transfer_submit', 39, 'distributed submission/progress/wait'),
    ('mpi_wrappers', 40, 'MPI wrapper'),
    ('transfer_wait', 42, 'distributed submission/progress/wait'),
]:
    r = types_run('--fail-on-findings', '--root-filter=' + root_name)
    assert r.returncode == 1 and expected in r.stdout, (root_name, r.stdout, r.stderr)
    assert types + ':' + str(line) + ':' in r.stdout, (root_name, r.stdout)
r = types_run('--fail-on-findings', '--root-filter=engine_lock')
assert 'LockEngine' in r.stdout and 'RegisterProgress' in r.stdout, r.stdout
r = types_run('--fail-on-findings', '--root-filter=rank_queries')
assert r.returncode == 0 and 'EFFECT ' not in r.stdout, (r.stdout, r.stderr)

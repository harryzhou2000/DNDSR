"""Enforce host pointer contracts using the CPU compile database, from the DNDSR root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys


# Check both declarations and instantiations in the migration path. Requiring
# the named headers prevents an include change from silently losing coverage.
SETUP = ('src/Geom/Setup', 'src/Geom/Setup/PartitionRows.hpp',
         'src/Geom/Setup/PartitionOrder.hpp', 'src/Geom/Setup/EntityHaloBatch.hpp',
         'src/Geom/Setup/MeshPhases.hpp')
NATIVE = ('src/Geom', 'src/CFV', 'src/Cauchy', 'src/DNDS/Algebra', 'src/DNDS/MPI')
PRODUCTION = NATIVE + ('src/Physics', 'src/Euler', 'src/EulerP', 'src/Solver',
                       'src/DNDS/Runtime/Communication')
MIGRATION = 'src/Cauchy/Core/Domain_Migration.cpp'


def run(checker, database, units, scopes, containers=False):
    args = [checker, '-p', database, '--unique-sites', '--fail-on-findings']
    if containers:
        args.append('--container-only')
    result = subprocess.run([*args, *('--scope=' + path for path in scopes), *units],
                            capture_output=True, text=True)
    lines = result.stdout.splitlines()
    if (result.returncode not in (0, 1) or not lines or
            not re.fullmatch(r'SUMMARY declarations=[1-9]\d* findings=\d+ exemptions=\d+', lines[-1])):
        raise ValueError(f'incomplete pointer check of {units}\n{result.stderr}\n{result.stdout}')
    records = [line for line in lines if line.startswith(('POINTER ', 'EXEMPT '))]
    if bool(result.returncode) != any(line.startswith('POINTER ') for line in records):
        raise ValueError(f'inconsistent pointer checker status for {units}')
    return records


def changed_lines(base):
    """Include staged, unstaged and untracked sources in the checkout."""
    output = subprocess.check_output(['git', 'diff', '--no-color', '--no-ext-diff', '--no-renames',
                                      '--unified=0', '--relative', '--dst-prefix=b/', base, '--', 'src'],
                                     text=True)
    changed = {}
    for line in output.splitlines():
        if line.startswith('+++ b/'):
            current = changed.setdefault(line[6:], set())
        elif match := re.match(r'^@@ -[0-9,]+ \+(\d+)(?:,(\d+))? @@', line):
            start = int(match[1])
            if match[2] != '0':
                current.update(range(start, start + int(match[2] or 1)))
    untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard',
                                         '-z', '--', 'src'], text=True)
    for filename in filter(None, untracked.split('\0')):
        with Path(filename).open('rb') as stream:
            changed[filename] = range(1, 1 + sum(1 for _ in stream))
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checker', type=Path, default=Path('workspace/runtime-check/dnds-pointer-check'))
    parser.add_argument('--database', type=Path, default=Path('build'))
    parser.add_argument('--jobs', type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ci', action='store_true', help='Check a bounded set of production entries')
    mode.add_argument('--since', metavar='REV', help='Also reject other pointer declarations on changed lines')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    database = args.database.resolve()
    checker = args.checker.resolve()
    root = Path.cwd().resolve()
    commands = json.loads((database / 'compile_commands.json').read_text())
    units = sorted({str(path.relative_to(root)) for row in commands
                    if (path := (Path(row['directory']) / row['file']).resolve()).is_relative_to(root / 'src')
                    and path.suffix in ('.cpp', '.cc', '.cxx')})
    setup = [MIGRATION, 'src/Geom/Transition/NativeMeshTransition.cpp', 'src/Geom/Setup/EntityHaloBatch.cpp']
    smoke = [MIGRATION, 'src/Cauchy/Discretization/FiniteVolume_LimitedVRExecution.cpp',
             'src/CFV/Operators/CartesianReconstruction.cpp']
    for name in set(setup + smoke):
        if name not in units or not Path(name).is_file():
            raise ValueError(f'missing host command or source for {name}')
    records = run(checker, database, setup, SETUP)
    if args.ci:
        records += run(checker, database, smoke, NATIVE, containers=True)
        print(f'CI checked {len(set(setup + smoke))} distinct host translation units')
    else:
        changed = changed_lines(args.since) if args.since else {}

        def inspect(unit):
            # Keep completion and failure local to one translation unit.
            group = run(checker, database, [unit], ['src'], containers=True)
            if changed:
                for line in run(checker, database, [unit], ['src']):
                    path, number = location(line, root)
                    if number in changed.get(path, ()):
                        group.append(line)
            return group

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for group in pool.map(inspect, units):
                for line in group:
                    path, number = location(line, root)
                    if (number in changed.get(path, ()) or
                            any(path.startswith(prefix + '/') for prefix in PRODUCTION)):
                        records.append(line)
        print(f'Checked {len(units)} host translation units under src')
    # Identical headers may be instantiated by several translation units.
    for line in sorted(set(records)):
        print(line)
    return int(any(line.startswith('POINTER ') for line in records))


def location(line, root):
    match = re.match(r'^\w+ (.+?):(\d+):\d+ ', line)
    if not match:
        raise ValueError(f'unrecognized checker output {line}')
    return str(Path(match[1]).resolve().relative_to(root)), int(match[2])


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        sys.exit(2)

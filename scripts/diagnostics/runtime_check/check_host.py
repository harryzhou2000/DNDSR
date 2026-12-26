"""Run the reviewed host entry through the strict communication checker from the DNDSR root."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checker', type=Path, default=Path('workspace/runtime-check/dnds-communication-check'))
    parser.add_argument('--database', type=Path, default=Path('build'))
    args = parser.parse_args()
    source = Path('src/Geom/Transition/NativeMeshAssembler.cpp').resolve()
    root = 'DNDS::Geom::NativeMeshAssembler::Assembly::NeedsSupport'
    try:
        # A nearby command inferred by ClangTool cannot establish coverage.
        commands = json.loads((args.database / 'compile_commands.json').read_text())
        matches = [row for row in commands if (Path(row['directory']) / row['file']).resolve() == source]
        if not source.is_file() or len(matches) != 1:
            parser.error(f'expected one host compilation command for {source}, found {len(matches)}')
        result = subprocess.run([str(args.checker.resolve()), '--annotated-only', '--fail-on-findings',
                                 '--root-filter=' + root, '--inspect-system-header=array',
                                 '--inspect-system-header=optional', '-p', str(args.database.resolve()),
                                 str(source)], text=True, stdout=subprocess.PIPE)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
    lines = result.stdout.splitlines()
    for line in lines:
        if not line.startswith('EFFECT-OWNER '):
            print(line)
    if result.returncode:
        return result.returncode
    # The checker filter is a substring selector. Require the approved exact
    # definition as well, so removing the annotation cannot yield a green job.
    roots = [line for line in lines if line.startswith('ROOT ')]
    if (len(roots) != 1 or not roots[0].startswith(f'ROOT {source}:') or not roots[0].endswith(' ' + root)
            or not any(line.startswith('SUMMARY ') and ' findings=0 ' in line for line in lines)):
        parser.error(f'incomplete checker coverage for {root} in {source}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

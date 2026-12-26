"""Run reviewed host entries through the strict communication checker from the DNDSR root."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def check_unit(args, commands, source, selector, roots, options):
    source = Path(source).resolve()
    # A nearby command inferred by ClangTool cannot establish coverage.
    matches = [row for row in commands if (Path(row['directory']) / row['file']).resolve() == source]
    if not source.is_file() or len(matches) != 1:
        raise ValueError(f'expected one host compilation command for {source}, found {len(matches)}')
    result = subprocess.run([str(args.checker.resolve()), '--annotated-only', '--fail-on-findings',
                             '--root-filter=' + selector, *options, '-p', str(args.database.resolve()),
                             str(source)], text=True, stdout=subprocess.PIPE)
    lines = result.stdout.splitlines()
    for line in lines:
        if not line.startswith('EFFECT-OWNER '):
            print(line)
    if result.returncode:
        return result.returncode
    # Filters select substrings. Check each exact symbol *and* its defining
    # file so an absent annotation, moved helper or overload cannot slip by.
    found = [line for line in lines if line.startswith('ROOT ')]
    if (len(found) != len(roots)
            or not all(any(line.startswith(f'ROOT {Path(path).resolve()}:') and line.endswith(' ' + symbol)
                           for line in found) for symbol, path in roots.items())
            or not any(line.startswith('SUMMARY ') and ' findings=0 ' in line for line in lines)):
        raise ValueError(f'incomplete checker coverage for {selector} in {source}')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checker', type=Path, default=Path('workspace/runtime-check/dnds-communication-check'))
    parser.add_argument('--database', type=Path, default=Path('build'))
    args = parser.parse_args()
    try:
        commands = json.loads((args.database / 'compile_commands.json').read_text())
        source = 'src/Geom/Transition/NativeMeshAssembler.cpp'
        root = 'DNDS::Geom::NativeMeshAssembler::Assembly::NeedsSupport'
        result = check_unit(args, commands, source, root, {root: source},
                            ['--inspect-system-header=array', '--inspect-system-header=optional'])
        if result:
            return result

        directory = Path('src/Cauchy/Discretization')
        namespace = 'DNDS::Cauchy::FiniteVolumeDetail::'
        helpers = {
            'PressureRatioWeight': 'PressureFluxBlend.hpp',
            'BlendFluxValue': 'PressureFluxBlend.hpp',
            'FluxKernelPolicy::NeedsPressureBounds': 'FiniteVolumeKernelPolicy.hpp',
            'FluxKernelPolicy::UsesDESDissipation': 'FiniteVolumeKernelPolicy.hpp',
        }
        result = check_unit(args, commands, directory / 'CPU/FiniteVolumeRHSKernels_Flow5.cpp', namespace,
                            {namespace + key: directory / path for key, path in helpers.items()},
                            ['--additional-root=' + key for key in helpers])
        if result:
            return result
        namespace = 'DNDS::Cauchy::FiniteVolume::LimitedVRWorkspace::Pass::'
        decisions = ('NeedsBranches', 'Temporal')
        return check_unit(args, commands, directory / 'FiniteVolume_LimitedVRExecution.cpp', namespace,
                          {namespace + key: directory / 'LimitedVRInternal.hpp' for key in decisions},
                          ['--additional-root=::Pass::' + key for key in decisions])
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    sys.exit(main())

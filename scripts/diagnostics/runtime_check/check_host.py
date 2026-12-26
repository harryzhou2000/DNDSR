"""Run reviewed host entries through the strict communication checker from the DNDSR root."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def checked_source(commands, source):
    source = Path(source).resolve()
    # A nearby command inferred by ClangTool cannot establish coverage.
    matches = [row for row in commands if (Path(row['directory']) / row['file']).resolve() == source]
    if not source.is_file() or len(matches) != 1:
        raise ValueError(f'expected one host compilation command for {source}, found {len(matches)}')
    return source


def check_unit(args, commands, source, selector, roots, options):
    source = checked_source(commands, source)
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


def check_group_callbacks(args, commands):
    """Follow typed per-domain callbacks through the FV providers to Runtime in a single graph."""
    ns = 'DNDS::Cauchy::'
    directory = Path('src/Cauchy/Discretization')
    providers = {
        directory / 'FiniteVolume.cpp': ns + 'FiniteVolumePreparation::BuildImpl',
        directory / 'FiniteVolume_Placement.cpp': ns + 'FiniteVolume::Placed',
        directory / 'FiniteVolume_WorkspaceFactory.cpp': ns + 'SpatialPreparation::Prepare',
        directory / 'FiniteVolume_HostWallColumns.cpp': ns + 'FiniteVolume::Workspace::PrepareHostWallColumns',
        directory / 'FiniteVolume_RHSQueued.cpp': ns + 'FiniteVolume::Workspace::PrepareWallBuffers',
        Path('src/Cauchy/Boundary/WallRaySearch.cpp'): ns + 'WallModel::BuildWallRayBatch',
        Path('src/DNDS/Runtime/Communication/RowTransfer.cpp'): 'DNDS::Runtime::FixedBindingBatch::Prepare',
        Path('src/DNDS/Runtime/Communication/RowTransfer_Route.cpp'): 'DNDS::Runtime::RowTransferPlan::KnownGroups',
    }
    wall_files = {
        directory / 'FiniteVolume_HostWallColumns.cpp': '::HostWallColumns::HostWallColumns',
        Path('src/Cauchy/Boundary/WallRaySearch.cpp'): '::Rays::March',
    }
    sources = [str(checked_source(commands, path)) for path in providers]
    # A coordinator may wait after posting the entire batch. Restrict the
    # prohibition to the loop. Phase records check definition coverage only.
    result = subprocess.run([str(args.checker.resolve()), '--annotated-only', '--jobs=2',
                             '--forbid-loop-waits=DNDS::Geom::Setup::PrepareGroups',
                             *('--root-file=' + str(path.resolve()) for path in wall_files),
                             *('--phase-owner=' + name for name in providers.values()),
                             '-p', str(args.database.resolve()), *sources], text=True, stdout=subprocess.PIPE)
    lines = result.stdout.splitlines()
    for line in lines:
        if line.startswith('PHASE-OWNER '):
            break
        print(line)
    if result.returncode:
        return result.returncode
    for path, name in providers.items():
        if not any(line.startswith(f'PHASE-OWNER {path.resolve()}:') and line.endswith(' ' + name)
                   for line in lines):
            raise ValueError(f'missing provider definition for {name} in {path}')
    if 'LOOP-GATE rejected=0 unmatched=0' not in lines:
        raise ValueError('missing PrepareGroups callback check')

    # A helper can accidentally take a provider even without using it.
    # Also inspect the annotated local wall operators, including constructors
    # reached through standard-library factories outside the parsed graph.
    local = set()
    for path, required in wall_files.items():
        roots = {line.split(' ', 2)[2] for line in lines if line.startswith(f'ROOT {path.resolve()}:')}
        if not any(name.endswith(required) for name in roots):
            raise ValueError(f'missing local operator {required} in {path}')
        local.update(roots)
    # The graph is seeded solely by the wall operators. A shared helper can
    # have just one shortest witness, irrespective of how many roots use it.
    effects = [line for line in lines if line.startswith('EFFECT ')]
    for effect in effects:
        print(effect)
    print(f'WALL-OPERATORS roots={len(local)} effects={len(effects)}')
    return int(bool(effects))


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
        result = check_unit(args, commands, directory / 'FiniteVolume_LimitedVRExecution.cpp', namespace,
                            {namespace + key: directory / 'LimitedVRInternal.hpp' for key in decisions},
                            ['--additional-root=::Pass::' + key for key in decisions])
        return result or check_group_callbacks(args, commands)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    sys.exit(main())

# Checking DNDSR Runtime callers

`dnds-runtime-check` examines the host C++ abstract syntax tree and local
control flow. Run it on the file that calls Runtime. It complements the
[lifetime annotations and caller contract](../../../docs/architecture/RuntimeCallerContract.md)
and [eager execution rules](../../../docs/architecture/EagerExecution.md).
It is an optional developer tool. The production build has no dependency
on the tool or on Clang libraries.

## Build and run

Use matching LLVM and Clang development packages with the `clang-cpp` and
`LLVM` CMake targets. This example uses LLVM 19 on Linux. From the DNDSR root
set `host_build` to a CPU Clang build configured with
`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`.

```bash
tool_build=workspace/runtime-check
host_build=workspace/plan65/build-clang
cmake -S scripts/diagnostics/runtime_check -B "$tool_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-19 \
    -DLLVM_DIR=/usr/lib/llvm-19/lib/cmake/llvm \
    -DClang_DIR=/usr/lib/llvm-19/lib/cmake/clang \
    -DPython3_EXECUTABLE="$PWD/venv/bin/python"
cmake --build "$tool_build"
ctest --test-dir "$tool_build" --output-on-failure
"$tool_build/dnds-runtime-check" --fail-on-findings -p "$host_build" \
    test/cpp/DNDS/test_EagerEngine.cpp
```

For a self-contained sample, put the compiler arguments after `--`, for
example `dnds-runtime-check sample.cpp -- -std=c++17 -Isrc`. The default
reports findings and returns zero on successful analysis. With
`--fail-on-findings`, Runtime findings return 1. Driver or parse errors
return 2. Stock compiler warnings remain separate. The
[compile-only fixture](tests/contracts.cpp) contains deliberately invalid
examples. CTest checks the rule and exact location of each finding and
rejects unexpected findings elsewhere in the fixture.

## Interpreting findings

| Rule suffix after `dnds-` | What to check |
| --- | --- |
| `temporary-borrow` | A stored iterator, pointer, reference or descriptor comes from a temporary access or backing store. Name its owner before taking the view. |
| `return-borrow` | Returning the borrow outlives a local lease or temporary backing store. Let the caller hold the lease. |
| `expired-borrow` | A saved borrow is used after the lease ends, including during replacement or scope exit. |
| `expired-lease` | Code requests another view from a moved or ended access. |
| `metadata-lifetime` | A returned borrow outlives a local immutable metadata publication, or a saved borrow is used after the last known local handle dies. Retain a copy of the owner through the final use. |
| `released-array` | `ReleaseOn` consumed this handle. Independent Array copies retain their own handles. |
| `eager-borrow` | A queued lambda captures a bare borrow and the lease expires before an observed completion. Prefer a declared operand. |
| `eager-escape` | A callback publishes an operand view or pointer to a global or reference capture. Copy the values if they must survive retirement. |
| `eager-order` | Two known lanes access the same Array and at least one writes it, with no observed ordering edge. |

```cpp
auto access = a.Read();
auto ptr = access.BorrowData();
access.Wait();
consume(ptr[0]); // dnds-expired-borrow
```

Keep the access active through the last use. Moving an access transfers
its pin. Registering a completion with `Complete` leaves the pin intact.

```cpp
auto producer = engine.CreateCPUStream();
auto consumer = engine.CreateCPUStream();
auto stale = producer.Record();
R::SubmitArrays(engine, producer, fill, R::Write(a));
consumer.WaitFor(stale);
R::SubmitArrays(engine, consumer, use, R::Read(a)); // dnds-eager-order
```

Record the producer event **after** the write. A wait imports the recorded
prefix, including transitive dependencies. `WaitFor` orders stream work.
`WaitHost` observes a completed prefix, and `Synchronize` or `Close` drains
the corresponding engine. A standalone `WaitFor` gives the host no license
to end a captured lease. A directly constructed zero-worker CPU engine
executes ready work inline. A foreign dependency can suspend that work.

Metadata ownership is tracked separately from lease completion. Constructing
a `MetadataBuffer` from a vector, `Generate` and `CopyTo` create publications.
Local shallow copies share a publication and a move transfers the handle.
On escape to an opaque call, capture, field or retained read, the checker
stops inferring when the last owner dies. It cannot establish the lifetime
of storage obtained from an arbitrary factory.

## Limits

1. Analysis covers nondependent functions in the main source file. It
   follows direct local bindings, copies, projections and moves. Facts are
   dropped at ambiguous joins and loop headers. Arbitrary helper calls,
   indirect mutations, object fields, pointer aliases and container storage
   require manual review. In particular, a helper can hide a valid join or
   an invalidation.
2. Ordering uses direct `SubmitArrays` operands on identifiable fresh lanes,
   including direct `ReadAs`, `WriteAs`, `ReadWriteAs` and
   `WithOrderedHandoff` forms. Opaque event imports weaken the analysis.
   The checker can inspect direct callback escapes in `SubmitArrayBatch`
   but does not reconstruct its operand vectors. External launchers, MPI,
   raw byte transfers and device execution lie outside the ordering check.
3. An empty report covers only the recognized patterns. Continue to retain
   owners, order releases, test failure paths and use dynamic access checks
   where required. No code is injected into the solver or its kernels.

## Communication inventory (experimental)

Use `--jobs=N` to parse independent groups of translation units in
parallel. The default is one. Each parser owns its working directory
and call graph. Definitions, callbacks and loop witnesses are merged
before reachability is computed, so a callee can live in another group.
A failed parse rejects the inventory. Run each build configuration
separately and check the exact source list against the compilation
database. Memory consumption increases with the parser count.

`dnds-communication-check` is a separate, offline advisory call-graph
inventory for Plan 44. It merges Clang canonical declaration USRs across
all translation units passed in one invocation; pass all defining TUs from
one build configuration together. Use `-p <compile-database-directory>` and
source paths, or compiler arguments after `--`. `--root-filter=<substring>`
limits roots by qualified name. The defaults include Cauchy Domain methods
and definitions in Cauchy Discretization and Operators files. Public
standalone adapters and distributed controllers in mixed files require
individual review. Mark additional entry points
with `[[clang::annotate("dnds_local_operator")]]`. The default exits zero for
findings; `--fail-on-findings` exits 1, and exits 2 if no roots match or a
parse/driver failure occurs. `--annotated-only` disables the path-based roots.
The [portable annotations](../../../src/DNDS/Core/CommunicationAnnotations.hpp)
are empty in builds without Clang host annotations. They have no runtime effect.
Declarations annotated `[[clang::annotate("dnds_communication_effect")]]`
are also effects. `EFFECT-OWNER` lists recognized direct effects regardless
of root reachability for ownership review.

Use `--loop-owner=<qualified-name-substring>` to inspect an outer
coordinator separately. Repeat the option for several owners in one
invocation or pass `--loop-owner='*'` for all parsed functions.
The report covers ordinary and range-based `for`, `while`
and `do` loops. Each `LOOP-WAIT` gives the loop location and a shortest
observed call path from a call site in that loop to a recognized blocking
MPI call or Runtime wait. A nonblocking start by itself is permitted.
A reachable internal agreement can still appear in the report.

For example, compare `--loop-owner=::Assemble` with
`--loop-owner=::PrepareMaterialSize` on the same build. An independent
foreground loop calling a complete exchange can serialize ranks. Waiting
once per smoothing pass after all ready foregrounds have been submitted
is a data dependency. The checker cannot distinguish those meanings or
decide whether a conditional wait executes. Inspect membership, loop
axis, unparsed definitions and submission order alongside the MPI
ordering test. Loop candidates are advisory and do not count toward
`--fail-on-findings`, which still applies to the separate local roots.
Always check `LOOP-SUMMARY` for matched loops.

Direct calls, constructors and local-object destructors are traversed, including template instances and
reachable non-system header definitions. It reports shortest discovered paths
to recognized distributed operations, indirect and virtual calls, and calls
whose definitions were not parsed. Local reductions are not classified as
network operations by name. This is an initial discovery aid, not a coverage
or ownership proof: review roots, overloads, queued callbacks, other destructor and
implicit call edges, specializations, annotations, unmatched effects and every
unknown manually. Local root parameter and result types, their immediate
record fields, and root method fields are checked for known distributed
capabilities and callback types. A raw execution stream can register
progress or reach the engine. A local operator should instead take
`Runtime::LocalCompute`. The checker follows calls on that facade without
attributing its private implementation handles to its callers.
Canonical types and typedef spelling chains
are inspected: an MPI handle represented as `int` is identified by its typedef,
not by treating every `int` as a handle. The known type-name list is not a
complete type system, and may produce false positives. Direct rank, size and clock
queries are not reported as communication effects. Lambda execution and
virtual dispatch are unknown until reviewed. Local-object and bound temporary
destructors are linked where Clang exposes them. It does not yet infer callback
registration, all destructor execution, privileged ownership or an inverse inventory of
unrecognized effects. Analyze each CPU/CUDA host configuration separately and reconcile
commands, parse failures and missing TUs before accepting results.

Use `--annotated-only --additional-root=BindCorrection::lambda@` to include
the local callback bodies under that method alongside annotated roots.
Repeat `--additional-root` to select other qualified names. The final
`--root-filter` also applies to these explicit selections. Lexical lambda
names include their source line and column. Capture initializers execute
in the enclosing scope. The conservative callback edge keeps an enclosing
root responsible for reviewing the body, even when the registration site
is opaque. A callback edge does not establish invocation or timing.

For a fixed sequence over a runtime set of meshes, prefer named methods
bound as non-type template arguments, for example
`each<&Mesh::Prepare>(meshes, count)`. The instantiated call
`(meshes[i].*Method)()` exposes the target to the checker. The
`communication_tests/phases.cpp` fixture checks a pack of such methods
and a cross-file violation. A pointer supplied as an ordinary argument
to a function template or retrieved from a runtime callback list remains
indirect. Strict mode rejects those unknown edges. Audit communication
order and completion separately from the local call graph.

## Strict host communication check

The hosted full-test CI lane (level 2) runs the communication fixtures
and checks an annotated Geom entry and four Cauchy helpers in the
configured CPU build. The
[assembler support predicate](../../../src/Geom/Transition/NativeMeshAssembler.cpp)
decides whether each mesh needs a node relation. The
[coordinator](../../../src/Geom/Transition/NodeSupports.hpp) owns the
subsequent agreement and inverse exchange. The Cauchy check starts from
the five-component flow kernel's compilation command. It selects
`PressureRatioWeight`, `BlendFluxValue`, `NeedsPressureBounds` and
`UsesDESDissipation` explicitly in their shared headers. These
pointwise pressure and flux policy functions must remain local.
The gate covers only the selected definitions and their callees.
Other annotations and CUDA remain under
review. The solver and self-hosted test jobs need no LLVM development tools.

Use the standalone tool build above and a native host build with
`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`. From the DNDSR root run

```bash
cmake --build workspace/runtime-check --target dnds-communication-check
ctest --test-dir workspace/runtime-check -R '^communication_check_contracts$' --no-tests=error --output-on-failure
python3 scripts/diagnostics/runtime_check/check_host.py --database build
```

The VS Code task **DNDSR: check host communication contract** runs the same
Python command with `workspace/runtime-check/dnds-communication-check` and
`build/compile_commands.json`. Point `--database` at the directory of your
CPU compilation database. When a build uses the Open MPI compiler wrapper
and its implicit MPI headers are absent from the recorded command, set
`CPLUS_INCLUDE_PATH="$(mpicxx --showme:incdirs | tr ' ' ':')"` for that
command. Clang also needs compatible OpenMP headers for OpenMP host builds.

The gate requires exactly one compile command per production source,
the selected definitions in the expected files and zero strict findings. It prints
reachable diagnostics and omits the separate `EFFECT-OWNER` inventory.
For the complete advisory report run the checker directly without the
root filter. A missing source, annotation, compiler command or parse is
an error. No full-target or CUDA coverage follows from this small gate.

By default, calls into unparsed system headers remain unknown.
`--inspect-system-header=<basename>` adds the Clang definitions found
in that header to the call graph. Repeat it for several headers. The gate
uses `array` and `optional` for the libstdc++ accessors used by the
predicate. This option grants no trust to function names. Calls into a
definition still carry its effects, and missing downstream definitions
still fail `--fail-on-findings`. Other library implementations and debug
assertion policies can expose additional calls and require review.

## Opt-in communication audit

Configure a CPU test build with `-DDNDS_COMMUNICATION_AUDIT=ON` and
`-DDNDS_BUILD_TESTS=ON`. This option defaults to off. It enables markers
only in Timeline, EagerEngine, NCCLTransfer, StageCoordinator,
Domain_ExplicitStage and the multidomain test. From the project root,
using that build in `build`,
run

```bash
cmake --build build --target dnds_test_cauchy_multidomain
timeout 120s mpirun -np 2 build/test/cpp/dnds_test_cauchy_multidomain \
  --test-case='Communication audit*,SSPRK collective count*'
```

Check that **two** cases run on each rank. The first deliberately issues a
direct reduction from a local scope and verifies that the PMPI interposer
sees it. It also checks CPU worker origin and progress from a previous
submission while another scope is active. The second checks two local
entries per domain and two controller reductions per stage over repeated
SSPRK3 steps. An idle rank still joins the controller reductions.

[CommunicationAudit](../../../src/DNDS/Diagnostics/CommunicationAudit.hpp)
captures an owner and process-local operation ID. A nested controller
marker cannot override a local caller. CPU commands, event notifications
and registered engine polls restore their captured origin for the duration
of the callback. In a Caliper build, `DNDS_TIMELINE=1` also records the
marked phase and callback or progress regions with that ID. No profiling
library is needed for the test.

The PMPI interposer observes only `MPI_Allreduce` and `MPI_Iallreduce` in
this test executable. Unmarked calls have no assigned owner. A passing
CPU run does not cover other MPI entry points, independent communication
workers, OpenMP child threads, CUDA or NCCL.

In a CUDA build with NCCL, the same audit option records each attempted
row exchange or allreduce at the provider. The operation captures its
origin on submission, so a reused binding can have different owners across
steps. `DNDS::Diagnostics::CommunicationAudit::NCCLSubmissions()` returns
cumulative process counts. Compare snapshots at quiescent boundaries.
`local` indicates a violation and `unmarked` indicates an unresolved
caller. `controller` counts submissions from marked controller scopes.
Counts include empty operations and may include rejected attempts.

With the Caliper timeline enabled, `Communication/NCCL/Submit/` labels
distinguish those three owners. Each submission ID links the corresponding
`GroupPost` and `GroupRetire` or `AllreducePost` and `AllreduceRetire`
regions across host callbacks. Group posting includes packing and unpacking
launches. Zero-count allreduces skip the post. Retirement marks host access
completion handling. These markers do not time GPU activity or establish
completion ordering, deadlock freedom or the legality of a local engine drain.

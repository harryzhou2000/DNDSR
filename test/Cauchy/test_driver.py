"""The Python run entry shares accepted-step, restart and output handling."""

import json
from pathlib import Path

import pytest
from mpi4py import MPI

from DNDSR import DNDS
from DNDSR.Cauchy import pyCauchy


@pytest.mark.mpi
def test_configured_run_and_resume(tmp_path):
    world = MPI.COMM_WORLD
    # Reverse control order to catch a hard-coded default communicator.
    group = world.Split(0, -world.rank)
    try:
        mpi = DNDS.MPIInfo(group.handle)
        folder = Path(group.bcast(str(tmp_path) if group.rank == 0 else None))
        mesh = Path(__file__).resolve().parents[2] / "data/mesh/IV10_20.cgns"
        case = {
            "defaults": {
                "mesh": {
                    "file": str(mesh), "dimension": 2,
                    "periodicLengths": [10, 10, 0],
                    "boundaryIds": {"PERIODIC_1": -1, "PERIODIC_1_DONOR": -4,
                                    "PERIODIC_2": -2, "PERIODIC_2_DONOR": -5},
                },
                "initialPrimitive": [1, 1, 1, 0, 1],
                "initialProfile": {"kind": "isentropicVortex", "strength": 1},
                "numerics": {"reconstruction": "constant", "limiter": "none"},
            },
            "domains": [{"name": "fluid"}],
            "time": {"method": "ssprk3", "steps": 2, "dt": 1e-5},
            "output": {"prefix": str(folder / "first"), "interval": 0,
                       "historyInterval": 1, "control": {"enabled": False}},
        }
        with pytest.raises(ValueError):
            pyCauchy(case if group.rank else {"bad": float("nan")}, mpi=mpi)
        if group.size > 1:
            with pytest.raises(ValueError, match="inconsistent restart"):
                pyCauchy(case, mpi=mpi, restart="invalid.h5" if group.rank else None)
        assert pyCauchy(case, mpi=mpi) == 0
        first = json.loads((folder / "first-summary.json").read_text())
        assert first["status"] == "target-reached"
        assert first["steps"] == 2
        assert first["time"] == pytest.approx(2e-5)
        case["output"]["prefix"] = str(folder / "second")
        path = folder / "resume.json"
        if group.rank == 0:
            path.write_text(json.dumps(case))
        group.Barrier()
        assert pyCauchy(path, mpi=mpi, restart=folder / "first-D0-final.h5") == 0
        second = json.loads((folder / "second-summary.json").read_text())
        assert second["status"] == "target-reached"
        assert second["time"] == pytest.approx(4e-5)
    finally:
        group.Free()

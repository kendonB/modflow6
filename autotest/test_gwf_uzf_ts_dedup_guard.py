"""Check UZF field updates when only some cells have time-series links."""

import flopy
import numpy as np
from framework import DNODATA, TestFramework


def build_model(test):
    name = test.name
    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=test.workspace)
    # The third period has two daily steps so the PET series must update twice.
    flopy.mf6.ModflowTdis(
        sim, nper=4, time_units="DAYS", perioddata=[(n, n, 1.0) for n in (1, 1, 2, 1)]
    )
    flopy.mf6.ModflowIms(sim, outer_dvclose=1e-12, inner_dvclose=1e-12)
    gwf = flopy.mf6.ModflowGwf(sim, modelname=name)
    # Two disconnected unit-area cells. Both heads stay above land surface,
    # so all infiltration is rejected and groundwater supplies the full PET.
    flopy.mf6.ModflowGwfdis(
        gwf, nlay=1, nrow=1, ncol=3, top=10.0, botm=0.0, idomain=[[[1, 0, 1]]]
    )
    flopy.mf6.ModflowGwfic(gwf, strt=12.0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=1.0)
    flopy.mf6.ModflowGwfsto(
        gwf, iconvert=0, storagecoefficient=True, ss=1.0, transient={0: True}
    )
    trailing_fields = (1.0, 0.12, 0.0, 0.0, 0.0)  # EXTDP through ROOTACT
    uzf = flopy.mf6.ModflowGwfuzf(
        gwf,
        nuzfcells=2,
        simulate_et=True,
        linear_gwet=True,
        packagedata=[
            (i, (0, 0, j), 1, -1, 0.1, 1.0, 0.1, 0.3, 0.2, 3.5)
            for i, j in enumerate((0, 2))
        ],
        perioddata={
            0: [(i, "rain", 0.01, *trailing_fields) for i in range(2)],
            1: [(0, "rain", 0.02, *trailing_fields), (1, 0.07, 0.03, *trailing_fields)],
            2: [(0, DNODATA, "et", *trailing_fields)],
            3: [(0, DNODATA, 0.04, *trailing_fields)],
        },
    )
    uzf.ts.initialize(
        filename=f"{name}.ts",
        time_series_namerecord=["rain", "et"],
        interpolation_methodrecord=["linearend", "linearend"],
        timeseries=[
            (0, 0.10, 0.01),
            (1, 0.10, 0.01),
            (2, 0.20, 0.01),
            (3, 0.30, 0.05),
            (4, 0.40, 0.06),
            (5, 0.50, 0.09),
        ],
    )
    uzf.obs.initialize(
        digits=16,
        continuous={
            "uzf.csv": [(f"infil{i}", "infiltration", (i,)) for i in range(2)]
            + [(f"et{i}", "uzf-gwet", (i,)) for i in range(2)]
        },
    )
    flopy.mf6.ModflowGwfoc(
        gwf, head_filerecord=f"{name}.hds", saverecord=[("HEAD", "ALL")]
    )
    return sim


def check_output(test):
    obs = np.genfromtxt(test.workspace / "uzf.csv", names=True, delimiter=",")
    np.testing.assert_array_equal(obs["time"], [1, 2, 3, 4, 5])
    finf = [[0.10, 0.10], [0.20, 0.07], [0.30, 0.07], [0.40, 0.07], [0.50, 0.07]]
    pet = np.array(
        [[0.01, 0.01], [0.02, 0.03], [0.05, 0.03], [0.06, 0.03], [0.04, 0.03]]
    )
    np.testing.assert_allclose(
        np.column_stack((obs["INFIL0"], obs["INFIL1"])), finf, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        np.column_stack((obs["ET0"], obs["ET1"])), -pet, rtol=0, atol=1e-12
    )
    # Unit storativity and daily steps give one unit of drawdown per unit of PET.
    with flopy.utils.HeadFile(test.workspace / f"{test.name}.hds") as hds:
        heads = hds.get_alldata()[:, 0, 0, [0, 2]]
    np.testing.assert_allclose(heads, 12.0 - pet.cumsum(axis=0), rtol=0, atol=1e-12)


def test_mf6model(function_tmpdir, targets):
    test = TestFramework(
        name="uzf-dedup-guard",
        workspace=function_tmpdir,
        targets=targets,
        build=build_model,
        check=check_output,
    )
    test.run()

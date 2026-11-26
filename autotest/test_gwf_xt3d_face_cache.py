"""Compare Newton flow and dispersive transport with uncached XT3D results."""

import flopy
import numpy as np
import pytest
from conftest import try_get_target
from framework import TestFramework

cases = ["xt3d-newton", "xt3d-dispersion"]
grid = dict(nlay=1, nrow=3, ncol=5, delr=2.0, delc=2.0, top=10.0, botm=0.0)
solver = dict(linear_acceleration="BICGSTAB", preconditioner_levels=5)


def boundary_heads(left, right):
    return [
        ((0, row, col), head + 0.5 * row, concentration)
        for row in range(grid["nrow"])
        for col, head, concentration in [(0, left, float(row == 1)), (4, right, 0.0)]
    ]


def build_model(test):
    name = test.name
    newton = name == "xt3d-newton"
    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=test.workspace)
    flopy.mf6.ModflowTdis(sim, nper=2, perioddata=[(1.0, 1 if newton else 2, 1.0)] * 2)
    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname="flow",
        newtonoptions="NEWTON" if newton else None,
        save_flows=True,
    )
    ims = flopy.mf6.ModflowIms(
        sim,
        filename="flow.ims",
        csv_outer_output_filerecord="outer.csv" if newton else None,
        **solver,
    )
    sim.register_ims_package(ims, [gwf.name])
    flopy.mf6.ModflowGwfdis(gwf, **grid)
    flopy.mf6.ModflowGwfic(gwf, strt=6.5)
    heads = {0: boundary_heads(8.0, 5.0)}
    if newton:
        # Omitting ANGLE2 selects NOZEE for the rotated horizontal tensor.
        npf = flopy.mf6.ModflowGwfnpf(
            gwf,
            icelltype=1,
            k=2.0,
            k22=0.4,
            angle1=25.0,
            xt3doptions=True,
        )
        cell = (0, 1, 2)
        flopy.mf6.ModflowUtltvk(npf, perioddata={1: [(cell, "K", 6.0)]})
        flopy.mf6.ModflowGwfhfb(
            gwf,
            maxhfb=1,
            stress_period_data=[(cell, (0, 1, 3), 0.02)],
        )
        # The well appends an inactive equation after the active grid cells.
        flopy.mf6.ModflowGwfmaw(
            gwf,
            nmawwells=1,
            packagedata=[(0, 0.1, 0.0, 6.5, "THIEM", 1)],
            connectiondata=[(0, 0, cell, 10.0, 0.0, 0.0, 0.0)],
            perioddata={0: [(0, "STATUS", "INACTIVE")]},
        )
    else:
        heads[1] = boundary_heads(4.0, 7.0)
        flopy.mf6.ModflowGwfnpf(gwf, k=1.0, save_specific_discharge=True)
        flopy.mf6.ModflowGwfsto(gwf, ss=0.01, transient={0: True})
        gwt = flopy.mf6.ModflowGwt(sim, modelname="tracer", save_flows=True)
        ims = flopy.mf6.ModflowIms(sim, filename="transport.ims", **solver)
        sim.register_ims_package(ims, [gwt.name])
        flopy.mf6.ModflowGwtdis(gwt, **grid)
        flopy.mf6.ModflowGwtic(gwt, strt=0.0)
        flopy.mf6.ModflowGwtmst(gwt, porosity=0.25)
        flopy.mf6.ModflowGwtadv(gwt, scheme="UPSTREAM")
        flopy.mf6.ModflowGwtdsp(gwt, alh=0.8, ath1=0.1)
        flopy.mf6.ModflowGwtssm(gwt, sources=[("CHD", "AUX", "CONCENTRATION")])
        flopy.mf6.ModflowGwtoc(
            gwt,
            concentration_filerecord="tracer.ucn",
            budget_filerecord="tracer.cbc",
            saverecord=[("CONCENTRATION", "ALL"), ("BUDGET", "ALL")],
        )
        flopy.mf6.ModflowGwfgwt(sim, exgmnamea=gwf.name, exgmnameb=gwt.name)
    flopy.mf6.ModflowGwfchd(
        gwf,
        pname="CHD",
        auxiliary="CONCENTRATION",
        stress_period_data=heads,
    )
    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord="flow.hds",
        budget_filerecord="flow.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    return sim


def check_output(test):
    ws = test.workspace
    reg = ws / "mf6_regression"
    if test.name == "xt3d-newton":
        iterations = np.genfromtxt(ws / "outer.csv", delimiter=",", names=True)
        for period in (1, 2):
            assert iterations["nouter"][iterations["kper"] == period].max() > 1

    with (
        flopy.utils.HeadFile(ws / "flow.hds") as hds,
        flopy.utils.HeadFile(reg / "flow.hds") as ref_hds,
    ):
        np.testing.assert_allclose(
            hds.get_alldata(), ref_hds.get_alldata(), rtol=1e-12, atol=1e-12
        )

    with (
        flopy.utils.CellBudgetFile(ws / "flow.cbc", precision="double") as cbc,
        flopy.utils.CellBudgetFile(reg / "flow.cbc", precision="double") as ref_cbc,
    ):
        for kstpkper in cbc.get_kstpkper():
            np.testing.assert_allclose(
                cbc.get_data(kstpkper=kstpkper, text="FLOW-JA-FACE")[0],
                ref_cbc.get_data(kstpkper=kstpkper, text="FLOW-JA-FACE")[0],
                rtol=1e-12,
                atol=1e-12,
            )

    if test.name == "xt3d-dispersion":
        with (
            flopy.utils.HeadFile(ws / "tracer.ucn", text="CONCENTRATION") as ucn,
            flopy.utils.HeadFile(reg / "tracer.ucn", text="CONCENTRATION") as ref_ucn,
        ):
            np.testing.assert_allclose(
                ucn.get_alldata(), ref_ucn.get_alldata(), rtol=1e-12, atol=1e-12
            )

        with (
            flopy.utils.CellBudgetFile(ws / "tracer.cbc", precision="double") as cbc,
            flopy.utils.CellBudgetFile(
                reg / "tracer.cbc", precision="double"
            ) as ref_cbc,
        ):
            for kstpkper in cbc.get_kstpkper():
                np.testing.assert_allclose(
                    cbc.get_data(kstpkper=kstpkper, text="FLOW-JA-FACE")[0],
                    ref_cbc.get_data(kstpkper=kstpkper, text="FLOW-JA-FACE")[0],
                    rtol=1e-12,
                    atol=1e-12,
                )


@pytest.mark.regression
@pytest.mark.parametrize("name", cases)
def test_mf6model(name, function_tmpdir, targets):
    try_get_target(targets, "mf6_regression")
    test = TestFramework(
        name=name,
        workspace=function_tmpdir,
        targets=targets,
        build=build_model,
        compare="mf6_regression",
        htol=1e-12,
        check=check_output,
    )
    test.run()

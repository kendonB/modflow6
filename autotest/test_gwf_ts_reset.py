"""Replace, clear, and restore boundary and auxiliary time-series links.

Each new WEL PERIOD block must discard both kinds of old link. An omitted
PERIOD block must preserve the current links, including subsequent changes
to the time-series value.
"""

import flopy
import numpy as np
from framework import TestFramework

expected_rates = np.array([-6.0, -2.0, -10.0, 0.0, -1.0, -1.5])
chd_head = 10.0
hydraulic_conductivity = 10.0
thickness = 10.0


def build_models(test):
    name = test.name
    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=test.workspace)
    flopy.mf6.ModflowTdis(
        sim,
        time_units="DAYS",
        nper=len(expected_rates),
        perioddata=[(1.0, 1, 1.0)] * len(expected_rates),
    )
    flopy.mf6.ModflowIms(
        sim,
        outer_dvclose=1e-12,
        inner_dvclose=1e-12,
        rcloserecord=1e-12,
        linear_acceleration="CG",
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname=name, save_flows=True)
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=1,
        nrow=1,
        ncol=3,
        delr=1.0,
        delc=1.0,
        top=thickness,
        botm=0.0,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=chd_head)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=hydraulic_conductivity)
    flopy.mf6.ModflowGwfchd(
        gwf,
        stress_period_data=[[(0, 0, 0), chd_head], [(0, 0, 2), chd_head]],
    )
    center = (0, 0, 1)
    wel = flopy.mf6.ModflowGwfwel(
        gwf,
        pname="WEL-1",
        save_flows=True,
        auxiliary=["MULT"],
        auxmultname="MULT",
        stress_period_data={
            0: [[center, "rate_a", "mult_a"]],
            1: [[center, "rate_b", "mult_b"]],
            2: [[center, -5.0, 2.0]],
            3: [],
            4: [[center, "rate_a", "mult_b"]],
            # Period 6 inherits the links, and rate_a changes at its start.
        },
    )
    wel.ts.initialize(
        filename=f"{name}.wel.ts",
        time_series_namerecord=["rate_a", "rate_b", "mult_a", "mult_b"],
        interpolation_methodrecord=["STEPWISE"] * 4,
        timeseries=[
            (0.0, -2.0, -4.0, 3.0, 0.5),
            (5.0, -3.0, -4.0, 3.0, 0.5),
            (6.0, -3.0, -4.0, 3.0, 0.5),
        ],
    )
    flopy.mf6.ModflowGwfoc(
        gwf,
        budget_filerecord=f"{name}.cbc",
        head_filerecord=f"{name}.hds",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    return sim


def check_output(test):
    name = test.name
    actual_rates = []
    with flopy.utils.CellBudgetFile(
        test.workspace / f"{name}.cbc", precision="double"
    ) as budget:
        for period, expected_rate in enumerate(expected_rates):
            records = budget.get_data(kstpkper=(0, period), text="WEL")
            boundary_count = sum(len(record) for record in records)
            expected_count = 0 if expected_rate == 0.0 else 1
            assert boundary_count == expected_count, (
                f"Period {period + 1}: expected {expected_count} wells, "
                f"got {boundary_count}"
            )
            actual_rates.append(sum(float(record["q"].sum()) for record in records))
    np.testing.assert_allclose(actual_rates, expected_rates, rtol=0.0, atol=1e-12)

    # With square cells, each confined connection has conductance K * b.
    # Center-cell balance: 2 * K * b * (h_chd - h_center) + q = 0.
    expected_heads = chd_head + expected_rates / (
        2.0 * hydraulic_conductivity * thickness
    )
    with flopy.utils.HeadFile(test.workspace / f"{name}.hds") as head_file:
        heads = head_file.get_alldata()
    np.testing.assert_allclose(heads[:, 0, 0, 1], expected_heads, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(heads[:, 0, 0, [0, 2]], chd_head, rtol=0.0, atol=1e-10)


def test_mf6model(function_tmpdir, targets):
    test = TestFramework(
        name="ts_reset",
        workspace=function_tmpdir,
        build=build_models,
        check=check_output,
        targets=targets,
    )
    test.run()

"""Check shared LINEAREND well rates and heads after an ATS retry."""

import flopy
import numpy as np
import pytest
from framework import TestFramework

records = [
    (0, 0, 0),
    (4, 4, -2),
    (8, 2, -5),
    (12, 6, -3),
    (16, 8, -6),
    (20, 4, -7),
    (24, 6, -4),
    (28, 2, -8),
    (32, 0, -5),
]


def build_models(test):
    sim = flopy.mf6.MFSimulation(sim_name=test.name, sim_ws=test.workspace)
    tdis = flopy.mf6.ModflowTdis(sim, perioddata=[(32, 1, 1.0)])
    tdis.ats.initialize(perioddata=[(0, 16.0, 1.0, 16.0, 1.0, 2.0)])
    # The linear solve is exact. Limit the head change in one outer iteration
    # so ATS halves the first step until the change fits within 1.25.
    flopy.mf6.ModflowIms(sim, outer_maximum=1, outer_dvclose=1.25, inner_dvclose=1e-12)
    gwf = flopy.mf6.ModflowGwf(sim, modelname=test.name)
    flopy.mf6.ModflowGwfdis(gwf, nrow=1, ncol=7, top=1.0, botm=0.0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=1.0)
    flopy.mf6.ModflowGwfic(gwf, strt=10.0)
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[((0, 0, col), 10.0) for col in (1, 3, 5)]
    )
    wells = [(0, "a"), (2, "b"), (4, "a"), (6, "b")]
    wel = flopy.mf6.ModflowGwfwel(
        gwf,
        stress_period_data=[((0, 0, col), series) for col, series in wells],
        save_flows=True,
    )
    wel.ts.initialize(
        timeseries=records,
        time_series_namerecord=[("a", "b")],
        interpolation_methodrecord=[("linearend", "linearend")],
    )
    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{test.name}.hds",
        budget_filerecord=f"{test.name}.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    return sim


def check_output(test):
    assert "will be retried" in (test.workspace / "mfsim.lst").read_text()
    gwf = test.sims[0].get_model()
    with gwf.output.head() as heads, gwf.output.budget() as budget:
        times = heads.get_times()
        np.testing.assert_array_equal(times, np.arange(1, 33))
        np.testing.assert_array_equal(budget.get_times(), times)
        record_times, a, b = np.array(records).T
        qa = np.interp(times, record_times, a)
        qb = np.interp(times, record_times, b)
        rates = np.column_stack((qa, qb, qa, qb))
        actual = np.stack([step["q"] for step in budget.get_data(text="WEL")])
        np.testing.assert_allclose(actual, rates, rtol=0, atol=1e-12)

        # Each well discharges to one or two fixed-head neighbours through
        # connections of unit conductance, so h = 10 + q / neighbour count.
        expected = np.full((len(times), 7), 10.0)
        expected[:, ::2] += rates / [1, 2, 2, 1]
        np.testing.assert_allclose(
            heads.get_alldata()[:, 0, 0], expected, atol=1e-12, rtol=0
        )


@pytest.mark.regression
def test_mf6model(function_tmpdir, targets):
    test = TestFramework(
        name="ts_cursor",
        workspace=function_tmpdir,
        targets=targets,
        build=build_models,
        check=check_output,
        compare="mf6_regression",
    )
    test.run()

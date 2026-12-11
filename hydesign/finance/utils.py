"""Helper functions for :mod:`hydesign.finance.finance`.

Conventions used throughout
---------------------------
* **Plant timeline.** Project year ``0`` is the first simulated year. The
  timeline runs from the first CAPEX payment (possibly before year 0) to the
  end of the last technology lifetime. CAPEX is paid at the start of a year;
  revenues, OPEX and taxes of operating year ``k - 1`` are booked at the end of
  that year, i.e. at ``k``.
* **Year zero.** ``ref_yr_inflation`` is the financial *year zero*: the year in
  which the inflation index is 1 (prices given in "real" money are prices of
  that year) and the year to which all values are discounted (NPV is a value
  in year zero). It is given on the project timeline, so a plant deployed in 2020
  (project year 0) and valued in 2026 has ``ref_yr_inflation = 6``. Cash flows
  before year zero are compounded to year zero, or left out with
  ``sink_cash_flows_before_year_zero``; NPV and IRR are of the cash flows from
  year zero on.
* **Real and nominal.** All prices and costs given to the model are real
  (year-zero money). They are converted to nominal money with the inflation
  index before taxes are computed.
* **Discount rate.** The WACCs are nominal, post-tax rates (after-tax WACC),
  applied to the nominal cash flow after tax. This is the common practice in
  corporate finance.
"""

import numpy as np
import numpy_financial as npf
import scipy as sp

HOURS_PER_YEAR = 365 * 24


# -----------------------------------------------------------------------
# Inflation and WACC
# -----------------------------------------------------------------------


def get_inflation_index(yr, inflation_yr, inflation, ref_yr_inflation=0):
    """This function calulates the inflation index time series.

    Parameters
    ----------
    yr : Years for eavaluation of the  inflation index
    inflation_yr : Yearly inflation curve. x-axis, time in years. To be used in interpolation.
    inflation : Yearly inflation curve.  To be used in interpolation.
    ref_yr_inflation : Referenece year, at which the inflation index takes value of 1.

    Returns
    -------
    inflation_index : inflation index time series at yr
    """
    inflation = np.atleast_1d(np.asarray(inflation, dtype=float))
    if inflation.size == 1:  # constant inflation
        infl = np.full(np.shape(yr), inflation[0])
    else:
        infl = np.interp(yr, np.atleast_1d(inflation_yr), inflation)

    ind_ref = np.where(np.array(yr) == ref_yr_inflation)[0]
    inflation_index = np.cumprod(1 + np.array(infl))
    inflation_index = inflation_index / inflation_index[ind_ref]

    return inflation_index


def calculate_WACC(
    CAPEX_w,
    CAPEX_s,
    CAPEX_b,
    CAPEX_sh=None,
    wind_WACC=None,
    solar_WACC=None,
    battery_WACC=None,
    **kwargs,
):
    """This function returns the weighted average cost of capital after tax, using solar, wind, and battery
    WACC. First the shared costs WACC is computed by taking the mean of the WACCs across all technologies.
    Then the WACC after tax is calculated by taking the weighted sum by the corresponding CAPEX.

    Wind / solar / battery form of :func:`weighted_WACC`.

    Parameters
    ----------
    CAPEX_w : CAPEX of the wind power plant
    CAPEX_s : CAPEX of the solar power plant
    CAPEX_b : CAPEX of the battery
    CAPEX_sh : CAPEX of the shared electrical costs (also accepted as CAPEX_el)
    wind_WACC : After tax WACC for onshore WT
    solar_WACC : After tax WACC for solar PV
    battery_WACC : After tax WACC for stationary storge li-ion batteries

    Returns
    -------
    WACC_after_tax : WACC after tax
    """
    if CAPEX_sh is None:
        CAPEX_sh = kwargs.get("CAPEX_el", 0)
    return weighted_WACC(
        CAPEX={
            "wind": CAPEX_w,
            "solar": CAPEX_s,
            "battery": CAPEX_b,
            "shared": CAPEX_sh,
        },
        WACC={
            "wind": wind_WACC,
            "solar": solar_WACC,
            "battery": battery_WACC,
            "shared": None,
        },
    )


def weighted_WACC(CAPEX, WACC):
    """CAPEX weighted average of the technology WACCs.

    Parameters
    ----------
    CAPEX : dict, technology name -> CAPEX
    WACC : dict, technology name -> WACC. ``None`` marks shared infrastructure,
        which gets the plain mean of the WACCs of the other technologies.
    """
    own_WACCs = [w for w in WACC.values() if w is not None]
    mean_WACC = sum(own_WACCs) / len(own_WACCs)
    numerator = 0
    for name in CAPEX:
        numerator = numerator + CAPEX[name] * (
            WACC[name] if WACC[name] is not None else mean_WACC
        )
    return numerator / sum(CAPEX.values())


# -----------------------------------------------------------------------
# Yearly quantities
# -----------------------------------------------------------------------


def yearly(x, N_years):
    """Yearly totals of an hourly quantity (e.g. MW -> MWh/year, Euro/h -> Euro/year).

    The series is split into ``N_years`` equally long years and the mean of
    each year is scaled to 365 * 24 hours. Works for any time resolution as
    long as ``x`` is expressed per hour.
    """
    return np.asarray(x, dtype=float).reshape(N_years, -1).mean(axis=1) * HOURS_PER_YEAR


def _year_activity(start_year, component_life_y, project_life_y):
    """1 in the operating years ``start_year .. start_year + component_life_y - 1``, else 0."""
    years = np.arange(project_life_y)
    return ((years >= start_year) & (years < start_year + component_life_y)).astype(
        float
    )


# -----------------------------------------------------------------------
# Technology level
# -----------------------------------------------------------------------


def technology_vectors(
    CAPEX, OPEX, decommissioning, lifetime, capex_phasing, depreciation_yr, depreciation
):
    """Vectors of a technology on its own timeline (real money).

    The timeline ``years`` is relative to the deployment year and runs from the
    first CAPEX payment to the end of the lifetime. CAPEX is paid at the start of
    a year; OPEX and depreciation of operating year ``k - 1`` are at ``k``.

    Parameters
    ----------
    CAPEX, OPEX, decommissioning : Costs of the technology
    lifetime : Lifetime [years]
    capex_phasing : dict with the payment years relative to deployment and the
        share of the CAPEX paid in each
    depreciation_yr, depreciation : Tax depreciation curve versus years since deployment

    Returns
    -------
    dict with ``years`` and the vectors ``CAPEX_vec`` (payments), ``OPEX_vec``,
    ``decommissioning_vec`` and ``depreciation_share_vec`` (share of the CAPEX
    depreciated each year)
    """
    years = np.arange(min(min(capex_phasing["years"]), 0), lifetime + 1)
    CAPEX_vec = np.zeros(len(years))
    for relative_year, share in zip(capex_phasing["years"], capex_phasing["shares"]):
        CAPEX_vec[years == relative_year] += CAPEX * share
    operating = (years >= 1) & (years <= lifetime)
    depreciation_share_vec = np.zeros(len(years))
    depreciation_share_vec[operating] = np.diff(
        np.interp(np.arange(lifetime + 1), depreciation_yr, depreciation)
    )
    return dict(
        years=years,
        CAPEX_vec=CAPEX_vec,
        OPEX_vec=OPEX * operating,
        decommissioning_vec=decommissioning * (years == lifetime),
        depreciation_share_vec=depreciation_share_vec,
    )


# -----------------------------------------------------------------------
# Plant level
# -----------------------------------------------------------------------


def shared_infrastructure(technologies, CAPEX, OPEX, land, end_year):
    """The shared infrastructure as technologies of the plant.

    * ``shared``: the grid connection, BOS, etc. (``CAPEX`` minus the largest land
      cost) and the shared ``OPEX``, deployed with the first technology.
    * ``shared land <technology>``: land bought when a technology needs more land
      than already bought (``land`` gives the land cost of each technology).

    Each follows the CAPEX phasing of the technology it is deployed with and
    lasts until ``end_year``.
    """
    in_deployment_order = sorted(
        technologies, key=lambda n: technologies[n]["deployment_year"]
    )

    def deployed_with(name, CAPEX, OPEX):
        t = technologies[name]
        return dict(
            CAPEX=CAPEX,
            OPEX=OPEX,
            deployment_year=t["deployment_year"],
            lifetime=end_year - t["deployment_year"],
            capex_phasing=t["capex_phasing"],
        )

    shared = {
        "shared": deployed_with(
            in_deployment_order[0],
            max(CAPEX - max(land.values(), default=0.0), 0.0),
            OPEX,
        )
    }
    land_bought = 0.0
    for name in in_deployment_order:
        if land.get(name, 0.0) > land_bought:
            shared[f"shared land {name}"] = deployed_with(
                name, land[name] - land_bought, 0.0
            )
            land_bought = land[name]
    return shared


def fold_to_year(values, timeline, year, discount_rate):
    """Values on the years ``year..end`` of the timeline; values before ``year`` are
    compounded to ``year`` with the discount rate."""
    before = timeline < year
    folded = np.array(values[~before], dtype=float)
    folded[0] += np.sum(
        values[before] * (1 + discount_rate) ** (year - timeline[before])
    )
    return folded


# -----------------------------------------------------------------------
# Cash flow, NPV and IRR
# -----------------------------------------------------------------------


def calculate_cash_flow(
    revenues,
    opex,
    capex,
    depreciation,
    decommissioning,
    inflation_index,
    tax_rate,
):
    """Yearly cash flow after tax (nominal money).

    All vectors are on the same timeline.

    Parameters
    ----------
    revenues : Revenues, real money
    opex : Operation and maintenance costs, real money
    capex : CAPEX payments, nominal money
    depreciation : Tax depreciation, nominal money
    decommissioning : Decommissioning costs, nominal money
    inflation_index : Inflation index
    tax_rate : Corporate tax rate

    Returns
    -------
    cash_flow : Cash flow on the timeline
    """
    # EBITDA: earnings before interest, taxes, depreciation and amortization, in nominal prices
    EBITDA = (revenues - opex) * inflation_index

    # EBIT: taxable income
    EBIT = EBITDA - depreciation

    # Taxes. A negative EBIT gives negative taxes, i.e. losses are assumed to
    # be offset against other taxable income of the owner.
    taxes = EBIT * tax_rate

    return EBITDA - taxes - capex - decommissioning


def calculate_IRR(cash_flow, NPV):
    """Internal rate of return. Set to 0 for projects that are not profitable."""
    if NPV > 0:
        return npf.irr(cash_flow)
    return 0


def calculate_NPV_IRR(
    Net_revenue_t,
    investment_cost,
    maintenance_cost_per_year,
    tax_rate,
    discount_rate,
    depreciation_yr,
    depreciation,
    development_cost,
    inflation_index,
):
    """A function to estimate the yearly cashflow using the net revenue time series, and the yearly OPEX costs.
    It then calculates the NPV and IRR using the yearly cashlow, the CAPEX, the WACC after tax, and the tax rate.

    All CAPEX at year 0 and constant OPEX.

    Parameters
    ----------
    Net_revenue_t : Net revenue time series
    investment_cost : Capital costs
    maintenance_cost_per_year : yearly operation and maintenance costs
    tax_rate : tax rate
    discount_rate : Discount rate
    depreciation_yr : Depreciation curve (x-axis) time in years
    depreciation : Depreciation curve at the given times
    development_cost : DEVEX
    inflation_index : Yearly Inflation index time-sereis

    Returns
    -------
    NPV : Net present value
    IRR : Internal rate of return
    """
    N = len(Net_revenue_t)
    investment_cost = float(np.asarray(investment_cost).item())
    capex = np.zeros(N + 1)
    capex[0] = investment_cost + development_cost
    cash_flow = calculate_cash_flow(
        revenues=np.insert(Net_revenue_t, 0, 0),
        opex=np.insert(
            np.full(N, float(np.asarray(maintenance_cost_per_year).sum())), 0, 0
        ),
        capex=capex,
        depreciation=investment_cost
        * technology_vectors(
            0, 0, 0, N, {"years": [0], "shares": [1]}, depreciation_yr, depreciation
        )["depreciation_share_vec"],
        decommissioning=np.zeros(N + 1),
        inflation_index=inflation_index,
        tax_rate=float(np.asarray(tax_rate).item()),
    )
    discount_rate = float(np.asarray(discount_rate).item())
    NPV = npf.npv(discount_rate, cash_flow)
    return NPV, calculate_IRR(cash_flow, NPV)


def solve_break_even(NPV_of_price, x0):
    """Price that gives NPV = 0 (least squares, start value ``x0``), at least 0."""
    out = sp.optimize.minimize(
        fun=lambda price: NPV_of_price(price) ** 2, x0=x0, method="SLSQP", tol=1e-10
    )
    return np.maximum(0, out.x)

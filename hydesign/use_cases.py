"""HyDesign use cases: technologies, inputs, revenue and metrics of each."""

import numpy as np

# -----------------------------------------------------------------------
# Technologies: the names of their cost inputs
# CAPEX, OPEX (list, summed), WACC ("mean": mean WACC of the other technologies),
# decommissioning and land (part of the shared CAPEX needed by the technology)
# -----------------------------------------------------------------------

tech_dict = {
    "wind": dict(
        CAPEX="CAPEX_w",
        OPEX=["OPEX_w"],
        WACC="wind_WACC",
        decommissioning="decommissioning_cost_tot_w",
        land="CAPEX_sh_w_land",
    ),
    "solar": dict(
        CAPEX="CAPEX_s",
        OPEX=["OPEX_s"],
        WACC="solar_WACC",
        decommissioning="decommissioning_cost_tot_s",
        land="CAPEX_sh_s_land",
    ),
    "battery": dict(
        CAPEX="CAPEX_b",
        OPEX=["OPEX_b"],
        WACC="battery_WACC",
        decommissioning="decommissioning_cost_tot_b",
        land="CAPEX_sh_b_land",
    ),
    "shared": dict(CAPEX="CAPEX_sh", OPEX=["OPEX_sh"], WACC="mean"),
    "ptg": dict(
        CAPEX="CAPEX_ptg", OPEX=["OPEX_ptg", "water_consumption_cost"], WACC="ptg_WACC"
    ),
    "P2MeOH": dict(
        CAPEX="CAPEX_P2MeOH",
        OPEX=[
            "OPEX_SOEC",
            "OPEX_DAC",
            "OPEX_reactor",
            "OPEX_MeOH_tank",
            "water_consumption_cost",
        ],
        WACC="P2MeOH_WACC",
    ),
    "sf": dict(CAPEX="CAPEX_sf", OPEX=["OPEX_sf"], WACC="discount_rate"),
    "cpv": dict(CAPEX="CAPEX_cpv", OPEX=["OPEX_cpv"], WACC="discount_rate"),
    "cst": dict(CAPEX="CAPEX_cst", OPEX=["OPEX_cst"], WACC="discount_rate"),
    "h2": dict(CAPEX="CAPEX_h2", OPEX=["OPEX_h2", "OPEX_h2_sh"], WACC="discount_rate"),
}

USE_CASES = {
    "standard": {"techs": ["wind", "solar", "battery", "shared"]},
    "BM": {"techs": ["wind", "solar", "battery", "shared"]},
    "HiFiEMS": {"techs": ["wind", "solar", "battery", "shared"]},
    "P2X": {"techs": ["wind", "solar", "battery", "shared", "ptg"]},
    "P2X_bidirectional": {"techs": ["wind", "solar", "battery", "shared", "ptg"]},
    "P2MeOH_bidirectional": {"techs": ["wind", "solar", "battery", "shared", "P2MeOH"]},
    "solarX": {"techs": ["sf", "cpv", "cst", "h2", "shared"]},
}


def cost_inputs(use_case):
    """Cost inputs of the technologies of a use case, plus the tax rate."""
    inputs = []
    for t in USE_CASES[use_case]["techs"]:
        names = [tech_dict[t]["CAPEX"], *tech_dict[t]["OPEX"], tech_dict[t]["WACC"]]
        names += [
            tech_dict[t][key]
            for key in ("decommissioning", "land")
            if key in tech_dict[t]
        ]
        for name in names:
            if name != "mean" and name not in [i[0] for i in inputs]:
                inputs.append((name, dict(val=0)))
    return inputs + [("tax_rate", dict(desc="Corporate tax rate"))]


def hourly(name, desc="", units=None):
    return (name, dict(desc=desc, units=units, shape="hourly"))


def steps(name, desc=""):
    return (name, dict(desc=desc, shape="steps"))


def mean_yearly(x, r):
    """Mean over the years of the yearly total of an hourly quantity."""
    return np.mean(r["yearly"](x))


def levelized(costs_per_year, first_costs, production_per_year, rate, r):
    """Real levelized cost: real costs (first costs in year 0) / production,
    discounted with the real rate given by the nominal rate and the inflation."""
    discount = r["inflation_index"] * (1 + rate) ** -np.arange(len(r["iy"]) + 1)
    level_costs = first_costs * discount[0] + np.sum(costs_per_year * discount[1:])
    level_production = np.sum(production_per_year * discount[1:])
    if level_production > 0:
        return level_costs / level_production
    return 1e6


# -----------------------------------------------------------------------
# Standard: wind, solar and battery selling to the grid
# (hpp_assembly, hpp_assembly_constantoutput, hpp_pywake, ...)
# -----------------------------------------------------------------------


def revenue_standard(v):
    return v["hpp_t_with_deg"] * v["price_t_ext"] - v["penalty_t"]


def power_standard(v):
    return v["hpp_t_with_deg"]


STANDARD = dict(
    description="Wind, solar and battery plant selling electricity to the grid",
    finance=dict(
        inputs=[
            hourly("price_t_ext"),
            hourly("hpp_t_with_deg", units="MW"),
            hourly("penalty_t"),
            *cost_inputs("standard"),
        ],
        revenue=revenue_standard,
        penalty="penalty_t",
        AEP=power_standard,
        break_even={"break_even_PPA_price": ("price_t_ext", 50)},
        outputs=[
            "CAPEX",
            "OPEX",
            "revenues",
            "NPV",
            "IRR",
            "NPV_over_CAPEX",
            "LCOE",
            "mean_AEP",
            "penalty_lifetime",
            "break_even_PPA_price",
            "CAPEX_w_vec",
            "CAPEX_s_vec",
            "CAPEX_b_vec",
            "CAPEX_sh_vec",
            "CAPEX_vec",
            "OPEX_w_vec",
            "OPEX_s_vec",
            "OPEX_b_vec",
            "OPEX_sh_vec",
            "OPEX_vec",
        ],
    ),
)
USE_CASES["standard"]["io"] = STANDARD

# -----------------------------------------------------------------------
# BM: day-ahead spot market plus balancing market (hpp_assembly_BM)
# -----------------------------------------------------------------------


def revenue_BM(v):
    """Revenue with degradation."""
    return (
        v["hpp_t_deg"] * v["price_t_ext"]
        + v["hpp_up_reg_t_deg"] * v["price_up_reg_t_ext"]
        - v["hpp_dwn_reg_t_deg"] * v["price_dwn_reg_t_ext"]
        - v["penalty_t_deg"]
        - v["penalty_t"]
    )


def revenue_BM_without_deg(v):
    return (
        v["hpp_t"] * v["price_t_ext"]
        + v["hpp_up_reg_t"] * v["price_up_reg_t_ext"]
        - v["hpp_dwn_reg_t"] * v["price_dwn_reg_t_ext"]
        - v["penalty_t"]
    )


def power_BM(v):
    """Spot-market power plus up-regulation minus down-regulation (without degradation)."""
    return v["hpp_t"] + v["hpp_up_reg_t"] - v["hpp_dwn_reg_t"]


def extra_outputs_BM(v, r):
    return {
        "revenues_without_deg": np.mean(r["yearly"](revenue_BM_without_deg(v))),
    }


BM = dict(
    description="Wind, solar and battery plant in the spot and balancing markets",
    finance=dict(
        inputs=[
            hourly("price_t_ext", "Electricity price time series"),
            hourly("hpp_t", "HPP power time series", "MW"),
            hourly("hpp_up_reg_t", "HPP up regulation power time series", "MW"),
            hourly("hpp_dwn_reg_t", "HPP down regulation power time series", "MW"),
            hourly("price_up_reg_t_ext", "Up regulation price time series"),
            hourly("price_dwn_reg_t_ext", "Down regulation price time series"),
            hourly(
                "penalty_t",
                "penalty for not reaching expected energy productin at peak hours",
            ),
            hourly("hpp_t_deg", "HPP power time series with degradation", "MW"),
            hourly(
                "hpp_up_reg_t_deg",
                "HPP up regulation power time series with degradation",
                "MW",
            ),
            hourly(
                "hpp_dwn_reg_t_deg",
                "HPP down regulation power time series with degradation",
                "MW",
            ),
            hourly(
                "penalty_t_deg",
                "penalty for not reaching expected energy productin at peak hours with degradation",
            ),
            *cost_inputs("BM"),
        ],
        revenue=revenue_BM,
        penalty="penalty_t",
        AEP=power_BM,
        break_even={"break_even_PPA_price": ("price_t_ext", 50)},
        extra_outputs=extra_outputs_BM,
        outputs=[
            "CAPEX",
            "OPEX",
            "revenues_without_deg",
            "revenues",
            "NPV",
            "IRR",
            "NPV_over_CAPEX",
            "LCOE",
            "mean_AEP",
            "penalty_lifetime",
            "break_even_PPA_price",
        ],
    ),
)
USE_CASES["BM"]["io"] = BM

# -----------------------------------------------------------------------
# HiFiEMS: high fidelity EMS with spot and balancing market bids at 15 min
# resolution (hpp_assembly_hifi, hpp_assembly_hifi_dems)
# -----------------------------------------------------------------------


def revenue_HiFiEMS(v):
    from hydesign.HiFiEMS.utils import _revenue_calculation

    parameter_dict = dict(v["parameter_dict"])
    parameter_dict.update(
        {
            "hpp_grid_connection": float(v["G_MW"][0]),  # in MW
            "wind_capacity": float(v["wind_MW"][0]),  # in MW
            "solar_capacity": float(v["solar_MW"][0]),  # in MW
            "battery_energy_capacity": float(v["b_E"][0]),  # in MWh
            "battery_power_capacity": float(v["b_P"][0]),  # in MW
            "battery_minimum_SoC": 1 - float(v["battery_depth_of_discharge"][0]),
        }
    )
    SM_revenue, _, _, BM_revenue, _ = _revenue_calculation(
        parameter_dict,
        v["P_HPP_SM_t_opt"],
        v["P_HPP_ts"],
        v["P_HPP_RT_refs"],
        v["SM_price_cleared"],
        v["BM_dw_price_cleared"],
        v["BM_up_price_cleared"],
        v["P_HPP_UP_bid_ts"],
        v["P_HPP_DW_bid_ts"],
        v["s_UP_t"],
        v["s_DW_t"],
        BI=1,
    )
    # Revenue per market time step -> per hour
    return (SM_revenue + BM_revenue) * v["intervals_per_hour"]


def power_HiFiEMS(v):
    return v["P_HPP_ts"]


HIFI_EMS = dict(
    description="Wind, solar and battery plant with high fidelity spot and balancing market EMS",
    finance=dict(
        inputs=[
            ("G_MW", dict(units="MW", desc="Grid size")),
            ("wind_MW", dict(units="MW", desc="Wind plant nominal size")),
            ("solar_MW", dict(units="MW", desc="Solar plant nominal size")),
            ("b_E", dict(desc="Battery energy storage capacity")),
            (
                "battery_depth_of_discharge",
                dict(desc="battery depth of discharge", units="MW"),
            ),
            ("b_P", dict(desc="Battery power capacity", units="MW")),
            *cost_inputs("HiFiEMS"),
            steps("P_HPP_SM_t_opt"),
            hourly("SM_price_cleared"),
            hourly("BM_dw_price_cleared"),
            hourly("BM_up_price_cleared"),
            steps("P_HPP_RT_refs"),
            steps("P_HPP_UP_bid_ts"),
            steps("P_HPP_DW_bid_ts"),
            steps("s_UP_t"),
            steps("s_DW_t"),
            steps("residual_imbalance"),
            steps("P_HPP_ts"),
            steps("P_curtailment_ts"),
            steps("P_charge_discharge_ts"),
            ("E_SOC_ts", dict(desc="", shape="steps+1")),
        ],
        intervals_per_hour=4,  # 15 min market time steps
        revenue=revenue_HiFiEMS,
        AEP=power_HiFiEMS,
        break_even={"break_even_PPA_price": ("SM_price_cleared", 50)},
        outputs=[
            "CAPEX",
            "OPEX",
            "NPV",
            "IRR",
            "NPV_over_CAPEX",
            "mean_AEP",
            "LCOE",
            "revenues",
            "break_even_PPA_price",
        ],
    ),
)
USE_CASES["HiFiEMS"]["io"] = HIFI_EMS

# -----------------------------------------------------------------------
# P2X: wind, solar, battery and an electrolyser producing hydrogen
# (hpp_assembly_P2X, hpp_pywake_p2x)
# The WACCs, the tax rate and the hydrogen price are constructor parameters.
# -----------------------------------------------------------------------

P2X_TIMESERIES = [
    hourly("price_t_ext", "Electricity price time series"),
    hourly("hpp_t", "HPP power time series", "MW"),
    hourly(
        "penalty_t", "penalty for not reaching expected energy production at peak hours"
    ),
    hourly("hpp_curt_t", "HPP curtailed power time series", "MW"),
    hourly("m_H2_t", "Produced Hydrogen", "kg"),
    hourly("m_H2_offtake_t", "Produced Hydrogen", "kg"),
    hourly("m_H2_demand_t_ext", "Hydrogen demand times series", "kg"),
    hourly("P_ptg_t", "Electrolyzer power consumption time series", "MW"),
]


def revenue_P2X(v):
    return (
        v["hpp_t"] * v["price_t_ext"]
        + v["m_H2_offtake_t"] * v["price_H2"]
        - v["penalty_factor_H2"] * (v["m_H2_demand_t_ext"] - v["m_H2_offtake_t"])
        - v["penalty_t"]
    )


def power_to_grid_P2X(v):
    return v["hpp_t"]


def power_to_grid_and_ptg_P2X(v):
    return v["hpp_t"] + v["P_ptg_t"]


def LCOH_P2X(v, r):
    """Levelized cost of hydrogen, electricity valued at the LCOE."""
    OPEX_ptg = v["OPEX_ptg"] + v["water_consumption_cost"]
    # yearly cost of the electricity consumed to produce hydrogen
    OPEX_ptg_el = r["LCOE"] * r["yearly"](v["P_ptg_t"])
    return levelized(
        costs_per_year=OPEX_ptg + OPEX_ptg_el,
        first_costs=v["CAPEX_ptg"],
        production_per_year=r["yearly"](v["m_H2_t"]),
        rate=v["ptg_WACC"],
        r=r,
    )


def extra_outputs_P2X(v, r):
    return {
        "LCOH": LCOH_P2X(v, r),
        "Revenue": np.sum(r["revenues"]),
        "annual_P_ptg": mean_yearly(v["P_ptg_t"], r),
        "annual_H2": mean_yearly(v["m_H2_t"], r),
    }


P2X = dict(
    description="Wind, solar and battery plant with an electrolyser selling hydrogen",
    finance=dict(
        inputs=[*P2X_TIMESERIES, *cost_inputs("P2X")],
        revenue=revenue_P2X,
        penalty="penalty_t",
        AEP=power_to_grid_P2X,
        LCOE_energy=power_to_grid_and_ptg_P2X,
        LCOE_technologies=["wind", "solar", "battery", "shared"],
        break_even={
            "break_even_H2_price": ("price_H2", 4),
            "break_even_PPA_price": ("price_t_ext", 50),
        },
        extra_outputs=extra_outputs_P2X,
        outputs=[
            "CAPEX",
            "OPEX",
            "NPV",
            "IRR",
            "NPV_over_CAPEX",
            "mean_AEP",
            "annual_H2",
            "LCOE",
            "LCOH",
            "Revenue",
            "annual_P_ptg",
            "penalty_lifetime",
            "break_even_H2_price",
            "break_even_PPA_price",
        ],
    ),
)
USE_CASES["P2X"]["io"] = P2X

# -----------------------------------------------------------------------
# P2X bidirectional: as P2X, but the electrolyser can also buy power from the
# grid (hpp_assembly_P2X_bidrectional)
# -----------------------------------------------------------------------


def revenue_P2X_bidirectional(v):
    """Grid power for the electrolyser is bought at grid_price_factor times the spot price."""
    return (
        v["hpp_t"] * v["price_t_ext"]
        + v["m_H2_offtake_t"] * v["price_H2"]
        - v["P_ptg_grid_t"] * v["grid_price_factor"] * v["price_t_ext"]
        - v["penalty_t"]
    )


def extra_outputs_P2X_bidirectional(v, r):
    return dict(
        extra_outputs_P2X(v, r),
        mean_Power2Grid=mean_yearly(v["hpp_t"], r),
        annual_P_ptg_H2=mean_yearly(v["P_ptg_grid_t"], r),
    )


P2X_BIDIRECTIONAL = dict(
    description="P2X plant where the electrolyser can also use power from the grid",
    finance=dict(
        inputs=[
            *P2X_TIMESERIES,
            hourly("P_ptg_grid_t", "Power from grid", "MW"),
            (
                "grid_price_factor",
                dict(
                    val=1.2, desc="Grid power price for the electrolyser / spot price"
                ),
            ),
            *cost_inputs("P2X_bidirectional"),
        ],
        revenue=revenue_P2X_bidirectional,
        penalty="penalty_t",
        AEP=power_to_grid_and_ptg_P2X,
        LCOE_technologies=["wind", "solar", "battery", "shared"],
        break_even={
            "break_even_H2_price": ("price_H2", 4),
            "break_even_PPA_price": ("price_t_ext", 50),
        },
        extra_outputs=extra_outputs_P2X_bidirectional,
        outputs=[
            "CAPEX",
            "OPEX",
            "NPV",
            "IRR",
            "NPV_over_CAPEX",
            "mean_Power2Grid",
            "mean_AEP",
            "annual_H2",
            "LCOE",
            "LCOH",
            "Revenue",
            "annual_P_ptg",
            "annual_P_ptg_H2",
            "penalty_lifetime",
            "break_even_H2_price",
            "break_even_PPA_price",
        ],
    ),
)
USE_CASES["P2X_bidirectional"]["io"] = P2X_BIDIRECTIONAL

# -----------------------------------------------------------------------
# P2MeOH bidirectional: green and grid methanol from SOEC, DAC and reactor
# (hpp_assembly_P2MeOH_bidirectional)
# -----------------------------------------------------------------------


def revenue_P2MeOH_bidirectional(v):
    return (
        v["P_HPP_t"] * v["elec_spot_price_t_ext"]
        + v["m_green_MeOH_dist_t"] * v["price_green_MeOH"]
        + v["m_grid_MeOH_reactor_t"] * v["price_grid_MeOH"]
        - v["P_purch_grid_t"] * v["elec_grid_price_t_ext"]
    )


def green_power_P2MeOH(v):
    """Power to the grid plus green power used by the methanol plant."""
    return (
        v["P_HPP_t"]
        + v["P_SOEC_green_t"]
        + v["P_green_reactor_t"]
        + v["P_green_heater_t"]
        + v["P_green_DAC_t"]
    )


def extra_outputs_P2MeOH_bidirectional(v, r):
    OPEX_P2MeOH = (
        v["OPEX_SOEC"] + v["OPEX_DAC"] + v["OPEX_reactor"] + v["water_consumption_cost"]
    )

    # Green methanol: the electricity is valued at the LCOE, per year
    OPEX_green_el = r["LCOE"] * r["yearly"](
        v["P_SOEC_green_t"]
        + v["P_green_heater_t"]
        + v["P_green_DAC_t"]
        + v["P_green_reactor_t"]
    )
    LCOgreenMeOH = levelized(
        costs_per_year=OPEX_P2MeOH + OPEX_green_el,
        first_costs=v["CAPEX_P2MeOH"],
        production_per_year=r["yearly"](v["m_green_MeOH_dist_t"]),
        rate=v["P2MeOH_WACC"],
        r=r,
    )

    # Grid methanol: the electricity is valued at the grid price of each hour, per year
    OPEX_grid_el = r["yearly"](
        v["elec_grid_price_t_ext"]
        * (
            v["P_SOEC_grid_t"]
            + v["P_grid_heater_t"]
            + v["P_grid_DAC_t"]
            + v["P_grid_reactor_t"]
        )
    )
    LCOgridMeOH = levelized(
        costs_per_year=OPEX_P2MeOH + OPEX_grid_el,
        first_costs=v["CAPEX_P2MeOH"],
        production_per_year=r["yearly"](v["m_grid_MeOH_reactor_t"]),
        rate=v["P2MeOH_WACC"],
        r=r,
    )

    return {
        "mean_Power2Grid": mean_yearly(v["P_HPP_t"], r),
        "annual_green_MeOH": mean_yearly(v["m_green_MeOH_dist_t"], r),
        "annual_grid_MeOH": mean_yearly(v["m_grid_MeOH_reactor_t"], r),
        "LCOgreenMeOH": LCOgreenMeOH,
        "LCOgridMeOH": LCOgridMeOH,
        "Revenue": np.sum(r["revenues"]),
        "annual_P_purch_grid": mean_yearly(v["P_purch_grid_t"], r),
        "annual_P_SOEC_green": mean_yearly(v["P_SOEC_green_t"], r),
    }


P2MEOH_BIDIRECTIONAL = dict(
    description="Wind, solar and battery plant producing green and grid methanol",
    finance=dict(
        inputs=[
            hourly("P_HPP_t", "HPP power time series", "MW"),
            hourly("P_green_reactor_t", "Reactor green power time series", "MW"),
            hourly("P_green_DAC_t", "DAC green power time series", "MW"),
            hourly("P_green_heater_t", "Heater green power time series", "MW"),
            hourly("P_SOEC_green_t", "SOEC green power time series", "MW"),
            hourly("P_grid_reactor_t", "Reactor grid power time series", "MW"),
            hourly("P_grid_DAC_t", "DAC grid power time series", "MW"),
            hourly("P_grid_heater_t", "Heater grid power time series", "MW"),
            hourly("P_SOEC_grid_t", "SOEC grid power time series", "MW"),
            hourly(
                "penalty_t",
                "penalty for not reaching expected energy productin at peak hours",
            ),
            hourly("P_curtailment_t", "HPP curtailed power time series", "MW"),
            hourly("elec_spot_price_t_ext", "Electricity price time series"),
            hourly(
                "elec_grid_price_t_ext", "Grid electricity purchase price time series"
            ),
            ("price_green_MeOH", dict(desc="Price of green methanol")),
            ("price_grid_MeOH", dict(desc="Price of grid methanol")),
            hourly("P_purch_grid_t", "Power purchased from the grid time series", "MW"),
            hourly("m_grid_MeOH_reactor_t", "Grid MeOH production time series", "kg"),
            hourly("m_green_MeOH_dist_t", "Green MeOH distribution time series", "kg"),
            hourly("m_MeOH_demand_t_ext", "Methanol demand times series", "kg"),
            *cost_inputs("P2MeOH_bidirectional"),
        ],
        revenue=revenue_P2MeOH_bidirectional,
        penalty="penalty_t",
        AEP=green_power_P2MeOH,
        LCOE_technologies=["wind", "solar", "battery", "shared"],
        break_even={
            "break_even_green_MeOH_price": ("price_green_MeOH", 4),
            "break_even_PPA_price": ("elec_spot_price_t_ext", 50),
        },
        extra_outputs=extra_outputs_P2MeOH_bidirectional,
        outputs=[
            "CAPEX",
            "OPEX",
            "NPV",
            "IRR",
            "NPV_over_CAPEX",
            "mean_Power2Grid",
            "mean_AEP",
            "annual_green_MeOH",
            "annual_grid_MeOH",
            "LCOE",
            "LCOgreenMeOH",
            "LCOgridMeOH",
            "Revenue",
            "annual_P_purch_grid",
            "annual_P_SOEC_green",
            "penalty_lifetime",
            "break_even_green_MeOH_price",
            "break_even_PPA_price",
        ],
    ),
)
USE_CASES["P2MeOH_bidirectional"]["io"] = P2MEOH_BIDIRECTIONAL

# -----------------------------------------------------------------------
# SolarX: solar field with concentrated PV, concentrated solar thermal and
# biogas-to-hydrogen (hpp_assembly_solarX)
# -----------------------------------------------------------------------


def revenue_solarX(v):
    return (
        v["hpp_t_ext"] * v["price_el_t_ext"]
        + v["h2_t_ext"] * v["price_h2_t_ext"]
        - v["penalty_t_ext"]
        - v["penalty_q_t_ext"]
    )


def power_solarX(v):
    return v["hpp_t_ext"]


def power_without_h2_solarX(v):
    return v["cpv_t_ext"] + v["p_st_t_ext"]


def extra_outputs_solarX(v, r):
    # Levelized cost of valued energy, with the costs of all technologies
    # (real, discounted with the real rate)
    index = r["inflation_index"]
    discount = index[1:] * (1 + v["discount_rate"]) ** -r["iy"]
    level_costs = np.sum(r["OPEX_total"] * discount) + r["CAPEX_total"] * index[0]
    revenues_discount = np.sum(r["revenues"] * discount)
    lcove = (
        level_costs * np.mean(v["price_el_t_ext"]) / revenues_discount
        if revenues_discount != 0
        else np.inf
    )
    return {
        "revenues": np.sum(r["revenues"]),
        "mean_AH2P": mean_yearly(v["h2_t_ext"], r),
        "lcove": lcove,
    }


SOLARX = dict(
    description="Solar field with CPV, CST and biogas-to-hydrogen",
    finance=dict(
        inputs=[
            hourly("hpp_t_ext", "HPP power time series", "MW"),
            hourly("hpp_curt_t_ext", "HPP curtailment power time series", "MW"),
            hourly("cpv_t_ext", "cpv power time series", "MW"),
            hourly("p_st_t_ext", "CSP power time series", "MW"),
            hourly("q_t_ext", "produced heat time series", "MW"),
            hourly("h2_t_ext", "H2 production time series", "kg/h"),
            hourly("biogas_t_ext", "Consumed biogas time series", "kg/h"),
            hourly("price_el_t_ext", "Electricity price time series"),
            hourly("price_h2_t_ext", "Hydrogen price time series"),
            hourly("price_biogas_t_ext", "Biogas price time series"),
            hourly(
                "penalty_t_ext",
                "penalty for not reaching expected energy production at peak hours",
            ),
            hourly(
                "penalty_q_t_ext", "penalty for not reaching expected heat production"
            ),
            *cost_inputs("solarX"),
        ],
        revenue=revenue_solarX,
        penalty="penalty_t_ext",
        AEP=power_solarX,
        LCOE_energy=power_without_h2_solarX,
        LCOE_technologies=["sf", "cpv", "cst", "shared"],
        break_even={
            "break_even_PPA_price": ("price_el_t_ext", 50),
            "break_even_PPA_price_h2": ("price_h2_t_ext", 50),
        },
        extra_outputs=extra_outputs_solarX,
        outputs=[
            "CAPEX",
            "OPEX",
            "NPV",
            "IRR",
            "NPV_over_CAPEX",
            "mean_AEP",
            "mean_AH2P",
            "LCOE",
            "revenues",
            "penalty_lifetime",
            "break_even_PPA_price",
            "break_even_PPA_price_h2",
            "lcove",
        ],
    ),
)
USE_CASES["solarX"]["io"] = SOLARX

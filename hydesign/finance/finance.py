"""Financial model of a hybrid power plant, for all use cases (see hydesign.use_cases)."""

import numpy as np
import numpy_financial as npf

from hydesign.finance.utils import (  # noqa: F401  (also re-exported)
    HOURS_PER_YEAR,
    _year_activity,
    calculate_cash_flow,
    calculate_IRR,
    calculate_NPV_IRR,
    calculate_WACC,
    fold_to_year,
    get_inflation_index,
    shared_infrastructure,
    solve_break_even,
    technology_vectors,
    weighted_WACC,
    yearly,
)
from hydesign.openmdao_wrapper import ComponentWrapper
from hydesign.use_cases import USE_CASES, tech_dict

SCHEDULABLE_TECHNOLOGIES = ("wind", "solar", "battery")


def _scalar(x):
    return float(np.asarray(x).sum())


class finance:
    """Financial model of a hybrid power plant."""

    def __init__(
        self,
        N_time=None,  # not used, a year is 365 * 24 h
        # Depreciation curve, vs. years since deployment
        depreciation_yr=(0, 25),
        depreciation=(0, 1),
        # Inflation curve
        inflation_yr=(0,),
        inflation=(0,),
        ref_yr_inflation=0,  # year zero: year of the real prices and of the NPV
        # CAPEX phasing of technologies without a schedule
        phasing_yr=(0,),
        phasing_CAPEX=(1,),
        life_y=25,
        project_life_y=None,
        life_h=None,
        technology_schedule=None,  # wind, solar, battery not in it are not deployed
        wind_operation_year=0,
        solar_operation_year=0,
        battery_operation_year=0,
        sink_cash_flows_before_year_zero=False,  # leave them out of NPV, IRR, break-even
        # LCOE options
        LCOE_include_decommissioning=False,
        LCOE_pre_tax_WACC=False,  # discount with WACC / (1 - tax rate)
        LCOE_sink_cash_flows_before_year_zero=False,  # costs and energy from year zero on
        use_case="standard",
        intervals_per_hour=None,  # default from the use case
        **parameters,  # fixed values of use-case inputs, e.g. price_H2 for P2X
    ):
        """Finance model of a use case."""
        self.use_case = USE_CASES[use_case]["io"]
        self.technologies = {
            name: tech_dict[name] for name in USE_CASES[use_case]["techs"]
        }
        self.use_case_name = use_case
        self.parameters = parameters

        # Lifetime
        if life_h is not None:
            self.project_life_y = int(np.ceil(life_h / HOURS_PER_YEAR))
            self.life_h = int(life_h)
            self.life_y = self.project_life_y
        else:
            self.project_life_y = int(project_life_y or life_y)
            self.life_h = self.project_life_y * HOURS_PER_YEAR
            self.life_y = int(life_y)
        if intervals_per_hour is None:
            intervals_per_hour = self.use_case["finance"].get("intervals_per_hour", 1)
        self.intervals_per_hour = intervals_per_hour
        self.life_steps = self.life_h * intervals_per_hour

        # Depreciation curve
        self.depreciation_yr = depreciation_yr
        self.depreciation = depreciation

        # Inflation curve and year zero
        self.inflation_yr = inflation_yr
        self.inflation = inflation
        self.ref_yr_inflation = int(ref_yr_inflation)
        self.sink_cash_flows_before_year_zero = sink_cash_flows_before_year_zero
        self.LCOE_include_decommissioning = LCOE_include_decommissioning
        self.LCOE_pre_tax_WACC = LCOE_pre_tax_WACC
        self.LCOE_sink_cash_flows_before_year_zero = (
            LCOE_sink_cash_flows_before_year_zero
        )

        # Deployment of each technology
        self.technology_schedule = technology_schedule
        self.default_capex_phasing = {
            "years": [int(y) for y in phasing_yr],
            "shares": list(np.asarray(phasing_CAPEX) / np.sum(phasing_CAPEX)),
        }
        self.operation_year = {
            "wind": int(wind_operation_year),
            "solar": int(solar_operation_year),
            "battery": int(battery_operation_year),
        }

        # Plant timeline: from the first CAPEX payment to the end of the last lifetime
        deployments = [
            d
            for d in (self.deployment(name) for name in self.technologies)
            if d is not None
        ]
        first_year = min(
            [0, self.ref_yr_inflation]
            + [
                d["deployment_year"] + min(min(d["capex_phasing"]["years"]), 0)
                for d in deployments
            ]
        )
        last_year = max(
            [self.project_life_y, self.ref_yr_inflation]
            + [d["deployment_year"] + d["lifetime"] for d in deployments]
        )
        self.timeline = np.arange(first_year, last_year + 1)

    def deployment(self, name):
        """Deployment year, lifetime and CAPEX phasing of a technology (None: not deployed)."""
        if name == "shared":
            return None  # follows the other technologies
        if self.technology_schedule is not None and name in SCHEDULABLE_TECHNOLOGIES:
            return self.technology_schedule.get(name)
        return dict(
            deployment_year=self.operation_year.get(name, 0),
            lifetime=self.life_y,
            capex_phasing=self.default_capex_phasing,
        )

    def values(self, inputs):
        """All values by name: input defaults, inputs, then constructor parameters."""
        fin = self.use_case["finance"]
        defaults = {name: meta["val"] for name, meta in fin["inputs"] if "val" in meta}
        return {
            "intervals_per_hour": self.intervals_per_hour,
            **defaults,
            **inputs,
            **self.parameters,
        }

    def compute(self, **inputs):
        """Financial metrics of the plant, in the order of ``output_names``."""
        fin = self.use_case["finance"]
        use_case_technologies = self.technologies
        N = self.project_life_y
        year_zero = self.ref_yr_inflation
        v = self.values(inputs)
        tax_rate = _scalar(v["tax_rate"])

        # ===================================================================
        # Technology level: each technology on its own timeline
        # ===================================================================
        technologies = {}
        for name, t in use_case_technologies.items():
            deployment = self.deployment(name)
            if deployment is None:
                continue
            technologies[name] = dict(
                technology=name,
                CAPEX=_scalar(v[t["CAPEX"]]),
                OPEX=sum(_scalar(v[key]) for key in t["OPEX"]),
                WACC=_scalar(v[t["WACC"]]),
                decommissioning=(
                    _scalar(v[t["decommissioning"]]) if "decommissioning" in t else 0.0
                ),
                deployment_year=deployment["deployment_year"],
                lifetime=deployment["lifetime"],
                capex_phasing=deployment["capex_phasing"],
            )

        # ===================================================================
        # Plant level
        # ===================================================================
        # Shared infrastructure, now that it is known which technologies are
        # deployed when. It gets the mean WACC of the other technologies.
        if "shared" in use_case_technologies and technologies:
            shared = use_case_technologies["shared"]
            land = {
                name: _scalar(v[use_case_technologies[name]["land"]])
                for name in technologies
                if "land" in use_case_technologies[name]
            }
            shared_technologies = shared_infrastructure(
                technologies,
                CAPEX=_scalar(v[shared["CAPEX"]]),
                OPEX=sum(_scalar(v[key]) for key in shared["OPEX"]),
                land=land,
                end_year=max(
                    t["deployment_year"] + t["lifetime"] for t in technologies.values()
                ),
            )
            for name, t in shared_technologies.items():
                technologies[name] = dict(
                    t, technology="shared", WACC=None, decommissioning=0.0
                )

        for t in technologies.values():
            t.update(
                technology_vectors(
                    t["CAPEX"],
                    t["OPEX"],
                    t["decommissioning"],
                    t["lifetime"],
                    t["capex_phasing"],
                    self.depreciation_yr,
                    self.depreciation,
                )
            )

        # Discount rate: CAPEX weighted WACC, of all technologies and of those in the LCOE
        LCOE_technologies = fin.get("LCOE_technologies", list(use_case_technologies))
        discount_rate = weighted_WACC(
            {name: t["CAPEX"] for name, t in technologies.items()},
            {name: t["WACC"] for name, t in technologies.items()},
        )
        LCOE_WACC = weighted_WACC(
            {
                name: t["CAPEX"]
                for name, t in technologies.items()
                if t["technology"] in LCOE_technologies
            },
            {
                name: t["WACC"]
                for name, t in technologies.items()
                if t["technology"] in LCOE_technologies
            },
        )

        # -------------------------------------------------------------------
        # 1) Timeline: from the first CAPEX payment to the end of the last lifetime
        # -------------------------------------------------------------------
        timeline = self.timeline
        inflation_index = get_inflation_index(
            yr=timeline,
            inflation_yr=self.inflation_yr,
            inflation=self.inflation,
            ref_yr_inflation=year_zero,
        )

        # -------------------------------------------------------------------
        # 2) Allocate the plant vectors, per technology of the use case (real money)
        # -------------------------------------------------------------------
        keys = ("CAPEX_vec", "OPEX_vec", "decommissioning_vec")
        plant = {
            name: {key: np.zeros(len(timeline)) for key in keys}
            for name in use_case_technologies
        }
        depreciation_vec = np.zeros(len(timeline))  # nominal money

        # -------------------------------------------------------------------
        # 3) Populate: place the vectors of each technology at its deployment year.
        # The depreciation is of the nominal CAPEX, with payments before project
        # year 0 compounded to project year 0.
        # -------------------------------------------------------------------
        for t in technologies.values():
            at = t["deployment_year"] + t["years"] - timeline[0]
            for key in keys:
                plant[t["technology"]][key][at] += t[key]
            CAPEX_nominal = np.zeros(len(timeline))
            CAPEX_nominal[at] = t["CAPEX_vec"] * inflation_index[at]
            depreciation_vec[at] += (
                np.sum(fold_to_year(CAPEX_nominal, timeline, 0, discount_rate))
                * t["depreciation_share_vec"]
            )

        # Plant vectors: sum over the technologies, year by year (real money)
        CAPEX_vec = np.sum([p["CAPEX_vec"] for p in plant.values()], axis=0)
        OPEX_vec = np.sum([p["OPEX_vec"] for p in plant.values()], axis=0)
        decommissioning_vec = np.sum(
            [p["decommissioning_vec"] for p in plant.values()], axis=0
        )

        # Revenues and production of the operating years 0..N-1 of the time series,
        # booked at the end of each year (real money, MWh)
        operating = (timeline >= 1) & (timeline <= N)

        def on_timeline(per_year):
            vector = np.zeros(len(timeline))
            vector[operating] = per_year
            return vector

        revenues = yearly(fin["revenue"](v), N)
        AEP_per_year = yearly(fin["AEP"](v), N)
        LCOE_energy_vec = on_timeline(yearly(fin.get("LCOE_energy", fin["AEP"])(v), N))

        # -------------------------------------------------------------------
        # 4) Cash flow
        # -------------------------------------------------------------------
        def cash_flow_of(revenues):
            return calculate_cash_flow(
                revenues=on_timeline(revenues),
                opex=OPEX_vec,
                capex=CAPEX_vec * inflation_index,
                depreciation=depreciation_vec,
                decommissioning=decommissioning_vec * inflation_index,
                inflation_index=inflation_index,
                tax_rate=tax_rate,
            )

        cash_flow = cash_flow_of(revenues)

        # -------------------------------------------------------------------
        # 5) The cash flows that are valued, from year zero on. Cash flows before
        # year zero are compounded to year zero, or left out if sunk.
        # -------------------------------------------------------------------
        def valued(cash_flow):
            if self.sink_cash_flows_before_year_zero:
                return cash_flow[timeline >= year_zero]
            return fold_to_year(cash_flow, timeline, year_zero, discount_rate)

        def NPV_of(valued_cash_flow):
            """NPV in year zero."""
            return npf.npv(discount_rate, valued_cash_flow)

        # -------------------------------------------------------------------
        # 6) Metrics
        # -------------------------------------------------------------------
        NPV = NPV_of(valued(cash_flow))
        IRR = calculate_IRR(valued(cash_flow), NPV)

        # Break-even prices: the constant price that gives NPV = 0
        break_even = {}
        for output_name, (price_name, x0) in fin["break_even"].items():

            def NPV_of_price(price, price_name=price_name):
                constant_price = price * np.ones_like(
                    np.asarray(v[price_name], dtype=float)
                )
                revenue_t = fin["revenue"](dict(v, **{price_name: constant_price}))
                return NPV_of(valued(cash_flow_of(yearly(revenue_t, N))))

            break_even[output_name] = self.solve_break_even(
                output_name, NPV_of_price, x0
            )

        # LCOE: nominal costs (CAPEX payments and OPEX) of the technologies in the
        # LCOE, discounted to year zero with their WACC. Real LCOE: the energy is
        # valued at a price that is constant in year-zero money (rises with
        # inflation); nominal LCOE: at a price that is constant in money of the day.
        if self.LCOE_pre_tax_WACC:
            LCOE_WACC = LCOE_WACC / (1 - tax_rate)
        LCOE_discount = (1 + LCOE_WACC) ** -(timeline - year_zero)
        if self.LCOE_sink_cash_flows_before_year_zero:
            LCOE_discount = LCOE_discount * (timeline >= year_zero)
        LCOE_cost_keys = ["CAPEX_vec", "OPEX_vec"]
        if self.LCOE_include_decommissioning:
            LCOE_cost_keys.append("decommissioning_vec")
        level_costs = sum(
            np.sum(plant[name][key] * inflation_index * LCOE_discount)
            for name in LCOE_technologies
            for key in LCOE_cost_keys
        )

        def levelized_cost(price_index):
            level_energy = np.sum(LCOE_energy_vec * price_index * LCOE_discount)
            return level_costs / level_energy if level_energy > 0 else 1e6

        # Real discount rate (Fisher), with the mean inflation of the operating years
        operating_index = inflation_index[(timeline >= 0) & (timeline <= N)]
        mean_inflation = (operating_index[-1] / operating_index[0]) ** (1 / N) - 1
        WACC_real = (1 + discount_rate) / (1 + mean_inflation) - 1

        LCOE = levelized_cost(inflation_index)  # in Euro/MWh of year zero
        LCOE_nominal = levelized_cost(1)

        # Outputs. Vectors on the project years 0..N: CAPEX nominal (early payments
        # compounded to project year 0), OPEX real per operating year.
        def CAPEX_output(CAPEX_real_vec):
            return fold_to_year(
                CAPEX_real_vec * inflation_index, timeline, 0, discount_rate
            )[: N + 1]

        CAPEX = np.sum(CAPEX_vec)  # total CAPEX (real)
        outputs = {
            "CAPEX": CAPEX,
            "OPEX": OPEX_vec.max(),
            "revenues": np.mean(revenues),
            "NPV": NPV,
            "IRR": IRR,
            "NPV_over_CAPEX": NPV / CAPEX,
            "LCOE": LCOE,
            "LCOE_nominal": LCOE_nominal,
            "mean_AEP": np.mean(AEP_per_year),
            **break_even,
            "WACC": discount_rate,
            "WACC_real": WACC_real,
            "inflation_index": inflation_index[(timeline >= 0) & (timeline <= N)],
            "cashflow_vec": fold_to_year(cash_flow, timeline, 0, discount_rate)[
                : N + 1
            ],
            "cashflow_valued_vec": valued(cash_flow),
            "CAPEX_vec": CAPEX_output(CAPEX_vec),
            "OPEX_vec": OPEX_vec[operating],
        }
        if "penalty" in fin:
            outputs["penalty_lifetime"] = np.sum(v[fin["penalty"]])
        for name, t in use_case_technologies.items():
            outputs[t["CAPEX"] + "_vec"] = CAPEX_output(plant[name]["CAPEX_vec"])
            outputs[t["OPEX"][0] + "_vec"] = plant[name]["OPEX_vec"][operating]

        # Use-case specific metrics
        if "extra_outputs" in fin:
            results = dict(
                outputs,
                revenues=revenues,
                yearly=lambda x: yearly(x, N),
                iy=np.arange(1, N + 1),
                CAPEX_total=CAPEX,
                OPEX_total=outputs["OPEX"],
            )
            outputs.update(fin["extra_outputs"](v, results))

        return [outputs[name] for name in self.output_names]

    def solve_break_even(self, output_name, NPV_of_price, x0):
        """Break-even price (overridable per output)."""
        return solve_break_even(NPV_of_price, x0)

    @property
    def output_names(self):
        """Use-case outputs, then the common outputs."""
        names = list(self.use_case["finance"]["outputs"])
        common = [name for name, _ in self.common_outputs() if name not in names]
        return names + common

    def common_outputs(self):
        """OpenMDAO outputs available for every use case."""
        n_points = [self.project_life_y + 1]
        outputs = [
            ("revenues", dict(desc="Mean yearly revenue (real)")),
            ("LCOE", dict(desc="Real levelized cost of energy (year-zero money)")),
            (
                "LCOE_nominal",
                dict(desc="Nominal levelized cost of energy (money of the day)"),
            ),
            ("WACC", dict(desc="CAPEX weighted WACC (nominal, post-tax)")),
            (
                "WACC_real",
                dict(desc="Real WACC: (1 + WACC) / (1 + mean inflation) - 1"),
            ),
            (
                "inflation_index",
                dict(desc="Inflation index, 1 in year zero", shape=n_points),
            ),
            ("cashflow_vec", dict(desc="Nominal post-tax cash flow", shape=n_points)),
            (
                "cashflow_valued_vec",
                dict(
                    desc="Cash flow of the NPV and IRR, from year zero on",
                    shape=[int(np.sum(self.timeline >= self.ref_yr_inflation))],
                ),
            ),
        ]
        for t in self.technologies.values():
            outputs.append(
                (
                    t["CAPEX"] + "_vec",
                    dict(desc="CAPEX payments (nominal)", shape=n_points),
                )
            )
            outputs.append(
                (
                    t["OPEX"][0] + "_vec",
                    dict(
                        desc="OPEX of each operating year (real)",
                        shape=[self.project_life_y],
                    ),
                )
            )
        outputs.append(
            ("CAPEX_vec", dict(desc="CAPEX payments (nominal)", shape=n_points))
        )
        outputs.append(
            (
                "OPEX_vec",
                dict(
                    desc="OPEX of each operating year (real)",
                    shape=[self.project_life_y],
                ),
            )
        )
        return outputs


FINANCE_OPTIONS = {
    "sink_cash_flows_before_year_zero": False,
    "LCOE_include_decommissioning": False,
    "LCOE_pre_tax_WACC": False,
    "LCOE_sink_cash_flows_before_year_zero": False,
}


def finance_options(sim_pars):
    """Optional finance switches from the simulation parameters, with their defaults."""
    return {
        name: sim_pars.get(name, default) for name, default in FINANCE_OPTIONS.items()
    }


class finance_comp(ComponentWrapper):
    """OpenMDAO component of :class:`finance`."""

    def __init__(self, **insta_inp):
        model = finance(**insta_inp)
        shapes = {
            "hourly": [model.life_h],
            "steps": [model.life_steps],
            "steps+1": [model.life_steps + 1],
        }
        inputs = []
        for name, meta in model.use_case["finance"]["inputs"]:
            if name in model.parameters:
                continue  # fixed by a constructor parameter
            meta = {k: val for k, val in meta.items() if val is not None}
            if "shape" in meta:
                meta["shape"] = shapes[meta["shape"]]
            inputs.append((name, meta))

        common = dict(model.common_outputs())
        outputs = [(name, common.get(name, {})) for name in model.output_names]

        super().__init__(
            inputs=inputs,
            outputs=outputs,
            function=model.compute,
            partial_options=[{"dependent": False, "val": 0}],
        )


def build_finance_vectors(
    technology_schedule,
    project_life_y,
    CAPEX_w,
    CAPEX_s,
    CAPEX_b,
    CAPEX_sh,
    OPEX_w,
    OPEX_s,
    OPEX_b,
    OPEX_sh,
    CAPEX_sh_fixed=0,
    CAPEX_sh_w_land=0,
    CAPEX_sh_s_land=0,
    discount_rate=0,
):
    """CAPEX and OPEX vectors of a scheduled wind / solar / battery plant (CAPEX_sh_fixed is unused)."""
    N = project_life_y
    zeros = np.zeros(N * HOURS_PER_YEAR)
    model = finance(life_y=N, technology_schedule=technology_schedule)
    outputs = dict(
        zip(
            model.output_names,
            model.compute(
                price_t_ext=zeros,
                hpp_t_with_deg=zeros,
                penalty_t=zeros,
                CAPEX_w=CAPEX_w,
                CAPEX_s=CAPEX_s,
                CAPEX_b=CAPEX_b,
                CAPEX_sh=CAPEX_sh,
                OPEX_w=OPEX_w,
                OPEX_s=OPEX_s,
                OPEX_b=OPEX_b,
                OPEX_sh=OPEX_sh,
                CAPEX_sh_w_land=CAPEX_sh_w_land,
                CAPEX_sh_s_land=CAPEX_sh_s_land,
                wind_WACC=discount_rate,
                solar_WACC=discount_rate,
                battery_WACC=discount_rate,
                tax_rate=0,
            ),
        )
    )
    vectors = {}
    for name, suffix in (
        ("wind", "w"),
        ("solar", "s"),
        ("battery", "b"),
        ("shared", "sh"),
    ):
        vectors[f"capex_{name}"] = outputs[f"CAPEX_{suffix}_vec"]
        vectors[f"opex_{name}"] = outputs[f"OPEX_{suffix}_vec"]
    vectors["capex_total"] = outputs["CAPEX_vec"]
    vectors["opex_total"] = outputs["OPEX_vec"]

    # Years in which shared CAPEX is spent
    land = {"wind": float(CAPEX_sh_w_land), "solar": float(CAPEX_sh_s_land)}
    shared = shared_infrastructure(
        technology_schedule,
        CAPEX=float(CAPEX_sh),
        OPEX=float(OPEX_sh),
        land={name: cost for name, cost in land.items() if name in technology_schedule},
        end_year=N,
    )
    vectors["shared_events"] = {}
    for t in shared.values():
        if t["CAPEX"] > 0:
            year = t["deployment_year"]
            vectors["shared_events"][year] = (
                vectors["shared_events"].get(year, 0.0) + t["CAPEX"]
            )
    return vectors

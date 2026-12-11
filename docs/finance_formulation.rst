Financial model
===============

This page describes how HyDesign computes the financial metrics of a hybrid
power plant: net present value (NPV), internal rate of return (IRR),
profitability index, break-even prices and levelized costs. 

Notation
--------

.. list-table::
   :widths: 20 80

   * - :math:`t`
     - Project year. Project year 0 is the year before the first operating
       year.
   * - :math:`t_0`
     - Year zero (``ref_yr_inflation``): the year of the real prices and the
       year the NPV is valued in.
   * - :math:`N`
     - Number of operating years of the time series (``life_y``).
   * - :math:`j`
     - Technology (wind, solar, battery, electrolyzer, ...).
   * - :math:`\tau_j,\ L_j`
     - Deployment year and lifetime of technology :math:`j`.
   * - :math:`\varphi_{j,s}`
     - CAPEX phasing: share of the CAPEX of technology :math:`j` paid in year
       :math:`s` relative to its deployment, typically before (:math:`s < 0`) and
       in (:math:`s = 0`) the deployment year; later payments (:math:`s > 0`)
       are allowed. The shares sum to one.
   * - :math:`C_j,\ M_j,\ X_j`
     - CAPEX, yearly OPEX and decommissioning cost of technology :math:`j`
       (real, year-zero money).
   * - :math:`\pi_t,\ i_t`
     - Inflation rate and inflation index.
   * - :math:`r_j,\ r`
     - WACC of technology :math:`j` and of the plant (nominal, post-tax).
   * - :math:`\tau_{tax}`
     - Corporate tax rate.
   * - :math:`R_t,\ E_t`
     - Revenue (real) and energy of operating year :math:`t`.

Conventions
-----------

* **Real input, nominal cash flow.** All prices and costs given to HyDesign are
  real, in money of year zero. They are converted to nominal money with the
  inflation index before taxes are computed, so the cash flow is nominal.
* **Nominal, post-tax discount rate.** The WACCs are nominal, after-tax rates,
  applied to the nominal cash flow after tax. 
* **Years** are 365 x 24 hours. CAPEX is paid at the start of a year; revenues,
  OPEX and taxes at the end of the year they belong to.

Timeline
--------

Every technology has its own deployment year, lifetime and CAPEX phasing (see
:doc:`technology_deployment`). Without a technology schedule, all technologies
are deployed in project year 0. The plant timeline runs from the
first CAPEX payment to the end of the last lifetime:

.. math::

   t \in \left[\ \min\!\big(0,\ t_0,\ \min_j(\tau_j + \min_s s)\big),\ \
   \max\!\big(N,\ t_0,\ \max_j(\tau_j + L_j)\big)\ \right]

Year zero can lie anywhere on this timeline. As an example a green-field plant valued at the
investment decision has :math:`t_0 = 0` (or :math:`t_0 < 0` if valued before
the first payments); a plant built in 2020 (project year 0), hybridized in
2035 and valued in 2026 has :math:`t_0 = 6`.

Inflation index
---------------

The inflation rate :math:`\pi_t` can be given as a scalar or can be linearly interpolated from the inflation
curve (``inflation_yr``, ``inflation``). The inflation index is calculated as:

.. math::

   i_t = \frac{\prod_{k \le t} (1 + \pi_k)}{\prod_{k \le t_0} (1 + \pi_k)}

where the products start at the first year of the timeline. A real amount
:math:`x` in year :math:`t` is the nominal amount :math:`x\, i_t`.

Costs of each technology
------------------------

On the plant timeline, technology :math:`j` has the CAPEX payments, the OPEX
and the decommissioning cost (all real):

.. math::

   C_{j,t} = C_j\, \varphi_{j,\,t-\tau_j}, \qquad
   M_{j,t} = M_j \ \ \text{for}\ \ \tau_j < t \le \tau_j + L_j, \qquad
   X_{j,t} = X_j \ \ \text{for}\ \ t = \tau_j + L_j

The shared infrastructure (grid connection, balance of system and land) is
split into a fixed part, paid with the first deployed technology, and land,
paid by each technology that needs more land than is already available. Its
OPEX runs from the first deployment to the end of the last lifetime. The plant
totals are :math:`C_t = \sum_j C_{j,t}`, :math:`M_t = \sum_j M_{j,t}` and
:math:`X_t = \sum_j X_{j,t}`.

Discount rate
-------------

The plant discount rate is the CAPEX weighted WACC of the deployed
technologies. The shared infrastructure gets the mean WACC of the other
technologies:

.. math::

   r = \frac{\sum_j C_j\, r_j}{\sum_j C_j}, \qquad
   r_{shared} = \frac{1}{n} \sum_{j \ne shared} r_j

The corresponding real rate (``WACC_real``) follows from Fisher's relation,
with the mean inflation :math:`\bar{\pi}` of the operating years:

.. math::

   r_{real} = \frac{1 + r}{1 + \bar{\pi}} - 1, \qquad
   1 + \bar{\pi} = \left( \frac{i_N}{i_0} \right)^{1/N}

Cash flow
---------

The yearly cash flow is nominal and after tax:

.. math::

   \begin{aligned}
   EBITDA_t &= (R_t - M_t)\, i_t \\
   EBIT_t &= EBITDA_t - DPR_t \\
   TAX_t &= \tau_{tax}\, EBIT_t \\
   CF_t &= EBITDA_t - TAX_t - C_t\, i_t - X_t\, i_t
   \end{aligned}

The revenue :math:`R_t` is the sum over the hours of operating year :math:`t`
of the use-case revenue, e.g. :math:`\sum_h (E_h P_h - PENALTY_h)` for a plant
selling electricity, plus hydrogen or methanol sales for the P2X use cases.

**Depreciation.** Each technology is depreciated from its deployment, following
the depreciation curve :math:`d(k)` (``depreciation_yr``, ``depreciation``,
share of the CAPEX depreciated :math:`k` years after deployment). The base is
the nominal CAPEX of the technology; payments before project year 0 are
compounded to project year 0:

.. math::

   DPR_t = \sum_j B_j \big( d(t - \tau_j) - d(t - \tau_j - 1) \big)
   \quad \text{for}\ \ \tau_j < t \le \tau_j + L_j, \qquad
   B_j = \sum_t C_{j,t}\, i_t\, (1 + r)^{\max(0,\,-t)}

Valuation: cash flows before year zero
--------------------------------------

The NPV and IRR are of the cash flows from year zero on. Cash flows before year
zero (e.g. CAPEX paid in year -1 of a green-field plant, or the years a plant
has already operated when it is hybridized) are either **folded** into year
zero, i.e. compounded with the discount rate (default), or **sunk**, i.e. left
out (``sink_cash_flows_before_year_zero: true``):

.. math::

   \widetilde{CF}_{t_0} =
   \begin{cases}
   CF_{t_0} + \sum_{t < t_0} CF_t\,(1 + r)^{t_0 - t} & \text{folded (default)} \\
   CF_{t_0} & \text{sunk}
   \end{cases}
   \qquad
   \widetilde{CF}_t = CF_t \ \ \text{for}\ \ t > t_0

Folding gives the value in year zero of the whole project. Sinking gives the
value of the decision taken in year zero, e.g. whether to hybridize an
existing plant, where the money already spent cannot be recovered.

Financial metrics
-----------------

**Net present value**, in year-zero money:

.. math::

   NPV = \sum_{t \ge t_0} \frac{\widetilde{CF}_t}{(1 + r)^{t - t_0}}

**Internal rate of return**: the rate that makes the NPV of the valued cash flow
zero. It is reported as 0 when :math:`NPV \le 0`.

.. math::

   \sum_{t \ge t_0} \frac{\widetilde{CF}_t}{(1 + IRR)^{t - t_0}} = 0

**Profitability index** (``NPV_over_CAPEX``), with the total real CAPEX:

.. math::

   PI = \frac{NPV}{\sum_t C_t}

**Break-even price**: the constant real price :math:`p^*` (e.g. of electricity or
hydrogen) that gives :math:`NPV = 0` when it replaces the price time series in
the revenue. The dispatch is not re-optimized for this price.

**Levelized cost of energy.** The LCOE uses the costs of the power plant
technologies (CAPEX payments, OPEX), the energy :math:`E_t` of the use case
(e.g. for P2X, the power sold plus the power to the electrolyser) and the CAPEX
weighted WACC :math:`r_L` of these technologies. HyDesign gives the real LCOE
(``LCOE``, constant in year-zero money) and the nominal LCOE (``LCOE_nominal``,
constant in money of the day), see `Real and nominal levelized costs`_:

.. math::

   LCOE = \frac{\sum_t \left( C_t + M_t \right) D_t}{\sum_{t=1}^{N} E_t\, D_t},
   \qquad
   LCOE_{nominal} = \frac{\sum_t \left( C_t + M_t \right) D_t}
                         {\sum_{t=1}^{N} E_t\, (1 + r_L)^{-(t - t_0)}},
   \qquad
   D_t = i_t\, (1 + r_L)^{-(t - t_0)}

By default, decommissioning and taxes are not included and the LCOE covers the
whole lifecycle. Options (all ``false`` by default):

* ``LCOE_include_decommissioning``: add the decommissioning costs :math:`X_t`.
* ``LCOE_pre_tax_WACC``: discount with the pre-tax rate
  :math:`r_L / (1 - \tau_{tax})`, since the LCOE is a pre-tax measure.
* ``LCOE_sink_cash_flows_before_year_zero``: only costs and energy from year
  zero on, e.g. the LCOE of the remaining life of an existing plant.

**Levelized cost of hydrogen** (real). The electrolyser CAPEX, its OPEX and the
electricity it uses, valued at the LCOE, per kg of hydrogen :math:`m_t`,
discounted with the electrolyser WACC :math:`r_{ptg}`:

.. math::

   LCOH = \frac{C_{ptg}\, D^{ptg}_0 + \sum_{t=1}^{N}
               \left( M_{ptg} + LCOE \cdot E^{ptg}_t \right) D^{ptg}_t}
               {\sum_{t=1}^{N} m_t\, D^{ptg}_t},
   \qquad
   D^{ptg}_t = i_t\, (1 + r_{ptg})^{-t}

The levelized costs of green and grid methanol (P2MeOH) have the same form.
For green methanol the electricity is valued at the LCOE; for grid methanol at
the grid price of each hour, :math:`\sum_h p^{grid}_h E^{grid}_h` per year.

Real and nominal levelized costs
--------------------------------

A levelized cost is consistent when real costs are discounted with a real rate,
or nominal costs with a nominal rate. With constant inflation :math:`\pi`, the
rates are related by :math:`(1 + r_{nom}) = (1 + r_{real})(1 + \pi)` and the
costs by :math:`C_{nom,t} = C_{real,t}\,(1 + \pi)^t`:

.. math::

   LCOE_{real} = \frac{\sum_t \left( C_{real,t} + M_{real,t} \right) (1 + r_{real})^{-t}}
                      {\sum_t E_t\, (1 + r_{real})^{-t}},
   \qquad
   LCOE_{nom} = \frac{\sum_t \left( C_{nom,t} + M_{nom,t} \right) (1 + r_{nom})^{-t}}
                     {\sum_t E_t\, (1 + r_{nom})^{-t}}

With an inflation curve, the real
discount factor follows from the inflation index:

.. math::

   (1 + r_{real})^{-(t - t_0)} \ \rightarrow\ D_t = i_t\,(1 + r_{nom})^{-(t - t_0)}

And the LCOE formula used by HyDesign becomes:

.. math::

   LCOE_{real} = \frac{\sum_t \left( C_{real,t} + M_{real,t} \right) D_t}
                        {\sum_{t=1}^{N} E_t\, D_t}

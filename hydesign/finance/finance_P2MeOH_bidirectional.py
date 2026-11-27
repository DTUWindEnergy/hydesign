"""Deprecated: use ``finance(use_case="P2MeOH_bidirectional")`` from
:mod:`hydesign.finance.finance`. Kept so existing scripts keep working."""

from hydesign.finance.finance import finance, finance_comp
from hydesign.finance.utils import solve_break_even


def calculate_break_even_PPA_price_P2MeOH_bidirectional(NPV_of_price, x0):
    return solve_break_even(NPV_of_price, x0)


def calculate_break_even_green_MeOH_price_bidirectional(NPV_of_price, x0):
    return solve_break_even(NPV_of_price, x0)


class finance_P2MeOH_bidirectional(finance):
    """Old interface: ``compute(inputs, outputs)`` fills the dict ``outputs``."""

    def __init__(self, **kwargs):
        super().__init__(use_case="P2MeOH_bidirectional", **kwargs)

    def compute(self, inputs, outputs):
        outputs.update(zip(self.output_names, super().compute(**inputs)))
        return outputs

    def solve_break_even(self, output_name, NPV_of_price, x0):
        solver = {
            "break_even_PPA_price": calculate_break_even_PPA_price_P2MeOH_bidirectional,
            "break_even_green_MeOH_price": calculate_break_even_green_MeOH_price_bidirectional,
        }[output_name]
        return solver(NPV_of_price=NPV_of_price, x0=x0)


def finance_P2MeOH_bidirectional_comp(**kwargs):
    return finance_comp(use_case="P2MeOH_bidirectional", **kwargs)

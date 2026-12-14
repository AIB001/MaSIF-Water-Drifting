"""Order head (OrderNet): a B-factor-blind network on the invariant candidate features that predicts the
relative crystallographic order of the water a candidate stands for, y = log(B_water / median B_protein).
No registry entry is needed: the order head is stored in its own checkpoint.
"""
from .order import OrderNet  # noqa: F401

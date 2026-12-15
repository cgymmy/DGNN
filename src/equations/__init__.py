"""Equation plugins bundled with DGNN."""

from .base import Equation, LossReport
from .conservation1d import ConservationLaw1DConfig, ConservationLaw1DWeakEquation
from .heat2d import Heat2DConfig, Heat2DWeakEquation
from .mhd1d import (
    NVAR as MHD1D_NVAR,
    brio_wu_primitive,
    conserved_to_primitive as mhd_conserved_to_primitive,
    fast_magnetosonic_speed,
    hll_flux as mhd_hll_flux,
    physical_flux_from_primitive as mhd_physical_flux,
    primitive_to_conserved as mhd_primitive_to_conserved,
    rusanov_flux as mhd_rusanov_flux,
)
from .poisson1d import Poisson1DConfig, Poisson1DWeakEquation
from .poisson2d import Poisson2DConfig, Poisson2DWeakEquation
from .registry import available_equations, create_equation, register_equation

__all__ = [
    "Equation",
    "ConservationLaw1DConfig",
    "ConservationLaw1DWeakEquation",
    "LossReport",
    "Heat2DConfig",
    "Heat2DWeakEquation",
    "MHD1D_NVAR",
    "brio_wu_primitive",
    "mhd_conserved_to_primitive",
    "fast_magnetosonic_speed",
    "mhd_hll_flux",
    "mhd_physical_flux",
    "mhd_primitive_to_conserved",
    "mhd_rusanov_flux",
    "Poisson1DConfig",
    "Poisson1DWeakEquation",
    "Poisson2DConfig",
    "Poisson2DWeakEquation",
    "available_equations",
    "create_equation",
    "register_equation",
]

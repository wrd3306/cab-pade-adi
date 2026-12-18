# -*- coding: utf-8 -*-
"""3-D wide-angle ADI parabolic-equation solver with one-sided upper conditions.

``pecore`` is a self-contained implementation of the split-step Padé ADI-PE
solver and its local absorbing boundary row:

* :mod:`pecore.pade`     Padé/Cayley coefficients, Strang-symmetric
  refraction half step, analytic reflection laws.
* :mod:`pecore.bc`       ghost-row upper conditions (``robin``, ``adaptive``,
  ``spectral``).
* :mod:`pecore.cap`      stretched-coordinate absorbing cap (the stable,
  absorptive upper boundary).
* :mod:`pecore.marcher`  2-D and 3-D ADI marchers, with optional terrain
  masking (PEC surface row at ``h(x,y)``) in the 3-D marcher.
* :mod:`pecore.ssft`     split-step Fourier references, including an
  odd-extended (mirror) form that satisfies PEC exactly and conserves
  energy.
* :mod:`pecore.metrics`  the two error metrics used in the comparisons, plus
  an energy-reflection helper.

The experiment scripts in the repository exercise these modules and write
their records to ``data/``.
"""

from .pade import (PADE22, NARROW, cayley, poles, refractivity_half,
                   reflection_first_order, reflection_from_alpha, alpha_azimuthal)
from .bc import TopBC
from .cap import PE2DStretched
from .cab import PE2DCAB, relation_reflection
from .cab3d import PE3DCAB
from .marcher import PE2D, PE3D, gaussian_field
from .ssft import SSFT, SSFTDirichlet
from .atmosphere import (free_space, standard_atmosphere, evaporation_duct,
                         get_profile, RangeProfile, range_dependent_duct,
                         profile_n2)
from .metrics import (to_db, rms_mainlobe_db, peak_angle_deg,
                      centroid_angle_deg, reflection_from_standings)

__all__ = [
    "PADE22", "NARROW", "cayley", "poles", "refractivity_half",
    "reflection_first_order", "reflection_from_alpha", "alpha_azimuthal",
    "TopBC", "PE2D", "PE3D", "PE2DStretched", "PE2DCAB", "PE3DCAB",
    "relation_reflection",
    "gaussian_field",
    "SSFT", "SSFTDirichlet",
    "free_space", "standard_atmosphere", "evaporation_duct", "get_profile",
    "RangeProfile", "range_dependent_duct", "profile_n2",
    "to_db", "rms_mainlobe_db", "peak_angle_deg", "centroid_angle_deg",
    "reflection_from_standings",
]

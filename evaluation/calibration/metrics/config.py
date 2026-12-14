"""Constants of the calibration measures."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


# Bounds applied to the predicted log-variance and to the variance before any measure is computed.
VAR_CLIP = (1e-6, 1e6)
LOGVAR_CLIP = (-15.0, 15.0)

# Nominal levels of the central intervals and the matching half-widths in units of sigma.
ALPHA_GRID = np.round(np.arange(0.01, 1.00, 0.01), 3).astype(np.float64)
Z_ALPHA_GRID = norm.ppf((1.0 + ALPHA_GRID) / 2.0).astype(np.float64)

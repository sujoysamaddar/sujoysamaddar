"""Lithium-ion cell data shared by the circuit-level ``Battery`` element and the EV-station simulator.

    cell_ocv(soc)        open-circuit voltage of one NMC cell (V) for a state of charge 0..1
    soc_from_ocv(v)      the inverse
"""
import numpy as np

# NMC cell open-circuit voltage against state of charge (typical shape: steep ends, flat middle)
OCV_SOC = np.array([0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
OCV_V = np.array([3.00, 3.35, 3.50, 3.60, 3.66, 3.72, 3.80, 3.88, 3.96, 4.04, 4.12, 4.20])


def cell_ocv(soc):
    return float(np.interp(soc, OCV_SOC, OCV_V))


def soc_from_ocv(v):
    return float(np.interp(v, OCV_V, OCV_SOC))

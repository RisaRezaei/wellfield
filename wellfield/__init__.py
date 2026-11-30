"""wellfield: pumping tests, protection zones, river water in wells and
injection-well screening for confined and leaky aquifers, in plain NumPy/SciPy."""
from .pumping_test import (theis_drawdown, fit_theis, fit_cooper_jacob, hantush_W, hantush_drawdown,
                           fit_hantush, fit_pumping_test, fit_recovery, model_drawdown)
from .regional_flow import fit_plane
from .flowfield import FlowField, Well, Boundary
from .zones import isochrones, connection, siting_scan, doublet_critical_distance, polygon_area, river_share
from .transport import ogata_banks, ade_1d, streamtube_breakthrough, crank_nicolson_1d

__version__ = '0.2.0'

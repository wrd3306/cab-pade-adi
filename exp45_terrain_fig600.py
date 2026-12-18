# -*- coding: utf-8 -*-
"""Regenerate the terrain figure from the stored exp20 JSON at 600 dpi.

The figure has a filled contour map (raster) and line panels; the journal
requires >= 600 dpi for the bitmap terrain plot and vector for line plots.
The line data of panel (b) are also written as a small CSV-like JSON so that a
vector panel can be added if needed.
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig_exp18

DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
out = json.load(open(os.path.join(DAT, "exp20_3d_terrain_cutcell.json")))
path = os.path.join(FIG, "exp20_3d_terrain_cutcell_600.png")
fig_exp18.make_figure(out, path, dpi=600)
print("wrote", path)

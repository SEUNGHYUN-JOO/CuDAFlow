# ONERA M6 volume grid for transonic validation (M=0.84, Re=14.6e6).
# Extrude the pyHyp M6 example surface (real ONERA-D sections + M6 planform,
# 9-block C-O with tip caps) to y+~1 (s0=3e-6). Writes CGNS + Plot3D.
import os
from pyhyp import pyHyp
src = "m6_large.fmt"  # path to your pyHyp M6 plot3d
options = {
    "inputFile": src, "fileType": "PLOT3D",
    "unattachedEdgesAreSymmetry": True, "outerFaceBC": "farfield",
    "autoConnect": True, "BC": {}, "families": "wall",
    "N": 89, "s0": 3.0e-6, "marchDist": 35.0, "nConstantStart": 1,
    "ps0": -1.0, "pGridRatio": -1.0, "cMax": 5.0,
    "epsE": 1.0, "epsI": 2.0, "theta": 3.0,
    "volCoef": 0.25, "volBlend": 0.0005, "volSmoothIter": 100, "kspreltol": 1e-4,
}
hyp = pyHyp(options=options)
hyp.run()
hyp.writePlot3D("m6L_vol.xyz")   # multiblock Plot3D (unformatted)
print("wrote m6L_vol.xyz")

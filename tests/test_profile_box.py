import numpy as np
from moasarc.profile_box import ProfileBoxConfig, build_profile_box

def test_invariant_profile_box_contains_profile_paths():
    y0=np.array([0.,20.,.1,.01,.001,.9,0.,0.,0.])
    scale=np.array([1.,.1,.001,.0001,.00001,.001,.01,.02,.02])
    def chi2(y): return float(np.sum(((np.asarray(y)-y0)/scale)**2))
    # Exact conditional optimizer for a diagonal toy: continuation interface.
    def reopt(j,fixed,x):
        z=y0.copy(); from moasarc.profile_box import InvariantCoordinates
        tr=InvariantCoordinates(); xz=tr.forward(z); xz[j]=fixed; z=tr.inverse(xz)
        return xz,chi2(z),True,"toy"
    box,report=build_profile_box(chi2,y0,reopt,config=ProfileBoxConfig(max_steps=8,envelope_samples=32))
    for point in report["profile_points"]:
        if point["success"]:
            from moasarc.profile_box import InvariantCoordinates
            y=InvariantCoordinates().inverse(np.asarray(point["solution"]))
            assert all(box[n][0] <= y[i] <= box[n][1] for i,n in enumerate(box))

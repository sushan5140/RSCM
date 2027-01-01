"""Full-year data + planting offset equals preselected crop-season weather."""

import numpy as np
import pandas as pd
import pytest

from RSCM_v1 import sim_cG


def _params():
    """Rice values from the distributed RUN_Python_Rice_v1.ipynb notebook."""
    cpara = dict(Tbase=12.0, k=0.4, RUE=2.49, SLA=0.016, beta1=0.45,
                 eGDD=30.0, pd=10)
    et = dict(a_ndvi=0.6, b_ndvi=0.35, d_para1=0.49, d_para2=0.8,
              VI_max=1.0, VI_min=0.01, kc_max=1.2, ini_D=30, dev_D=30,
              mid_D=50, late_D=40, k_ini=1.05, k_mid=1.2, k_end=0.6,
              fC_soil=0.29, wiltPoint=0.15, REW=9.5, kc_opt=0, ke_opt=0,
              kr_opt=1)
    ppara = dict(pmGDD=775, fg1=0.05, fg2=0.02, a1=0.0064, b1=0.0097,
                 a2=7.871, b2=3.781)
    lpara = dict(lat=34.0, elev=14, k_Rs=0.11)
    # Notebook initial guess, no refitting to either representation.
    para = np.array([0.1, 0.00125, 0.00125, 0.02, 750.0])
    return para, et, ppara, lpara, cpara


@pytest.mark.parametrize("year", [2021, 2022])
@pytest.mark.parametrize("start", [130, 148])
def test_same_season_same_daily_outputs(year, start):
    weather = np.genfromtxt(f"Data/Gwangju_{year}.wxd")
    observed = np.genfromtxt(f"Data/LAI_N_basal_rice_{year}.OBS")
    obs = pd.DataFrame({"ODOY": observed[:, 0], "OLAI": observed[:, 1]})
    para, et, pp, lp, cp = _params()

    y_full, full = sim_cG(para, obs, et, pp, lp, cp, start, weather)
    y_crop, crop = sim_cG(para, obs, et, pp, lp, cp, 0, weather[start:])

    np.testing.assert_array_equal(full["DOY"], weather[start:start+150, 0])
    np.testing.assert_array_equal(crop["DOY"], full["DOY"])
    np.testing.assert_allclose(y_full, y_crop)
    # Positive controls: already-correct weather accesses must not regress.
    unaffected = ["DOY", "DAP", "GDD", "OLAI", "LAI", "AGDM", "NPP", "PGP"]
    np.testing.assert_allclose(full[unaffected], crop[unaffected], equal_nan=True)
    np.testing.assert_allclose(full[["GPP", "ETc"]], crop[["GPP", "ETc"]])

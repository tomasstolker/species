import numpy as np
import pytest

from species.util.model_util import apply_obs


def test_nan_at_last_wavelength():
    """Only the NaN flux should be replaced with its neighbor."""

    model_wavel = np.linspace(1.0, 2.0, 1000)
    model_flux = model_wavel.copy()
    model_flux[-1] = np.nan
    data_wavel = np.linspace(1.1, 1.9995, 10)

    flux = apply_obs(
        model_flux=model_flux, model_wavel=model_wavel, data_wavel=data_wavel
    )

    assert np.all(np.isfinite(flux))
    assert flux[0] == pytest.approx(1.1, abs=1e-3)
    assert flux[-1] == pytest.approx(flux[-2])

import numpy as np
import pytest

from species.data.database import Database
from species.util.test_util import create_synthetic_database


@pytest.fixture
def database(tmp_path, monkeypatch):
    create_synthetic_database(str(tmp_path), wavel_sampling=10000.0)
    monkeypatch.setenv("SPECIES_CONFIG", str(tmp_path / "species_config.ini"))
    monkeypatch.chdir(tmp_path)

    return Database()


PARAM = {"teff": 1500.0, "logg": 4.0, "radius": 1.2, "parallax": 50.0}


def get_spectrum(wavel, spec_res, param=None):
    from species.read.read_model import ReadModel

    read_model = ReadModel("synthetic", wavel_range=(0.6 * wavel[0], 1.6 * wavel[-1]))

    return read_model.get_model(
        dict(PARAM if param is None else param), spec_res=spec_res, wavel_resample=wavel
    ).flux


def get_lnlike(fit, **kwargs):
    param = {**PARAM, **kwargs}

    return fit._lnlike_func(np.array([param[item] for item in fit.cube_index]))


def test_model_at_spectrum_edges(database):
    """The low-resolution model should not be affected by the edges."""

    from species.fit.fit_model import FitModel

    wavel = np.linspace(0.957, 1.65, 39)
    flux = get_spectrum(wavel, 30.0)
    error = 0.05 * flux

    database.add_object(
        "test",
        parallax=(50.0, 0.1),
        spectrum={"IFS": (np.column_stack([wavel, flux, error]), None, 30.0)},
    )

    fit = FitModel(
        "test", "synthetic", bounds={"teff": (1000.0, 2000.0)}, inc_phot=False
    )

    # Zero residuals so only the normalization remains
    ln_norm = -0.5 * np.sum(np.log(2.0 * np.pi * error**2))

    assert get_lnlike(fit) == pytest.approx(ln_norm, abs=1e-3)


def test_low_resolution_covariance_and_rad_vel(database):
    """R = 18 data with covariance and RV should yield finite, accurate lnL."""

    from species.fit.fit_model import FitModel

    wavel = np.geomspace(1.16, 2.37, 22)
    param = {**PARAM, "rad_vel": 20.0}
    flux = get_spectrum(wavel, 18.0, param=param)
    error = 0.05 * flux
    cov = np.diag(error**2)

    database.add_object(
        "test_r18",
        parallax=(50.0, 0.1),
        spectrum={"CHARIS": (np.column_stack([wavel, flux, error]), cov, 18.0)},
    )

    fit = FitModel(
        "test_r18",
        "synthetic",
        bounds={"teff": (1000.0, 2000.0), "rad_vel": (-100.0, 100.0)},
        inc_phot=False,
    )

    ln_norm = -0.5 * np.sum(np.log(2.0 * np.pi * error**2))
    ln_like = get_lnlike(fit, rad_vel=20.0)

    assert np.isfinite(ln_like)
    assert ln_like == pytest.approx(ln_norm, abs=1e-3)

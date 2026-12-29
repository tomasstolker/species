import numpy as np
import pytest

from species.data.database import Database
from species.util.test_util import create_synthetic_database


@pytest.fixture
def database(tmp_path, monkeypatch):
    create_synthetic_database(str(tmp_path))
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


def test_flux_scaling_normalization(database):
    """The likelihood is the probability density of the measured fluxes."""

    from species.fit.fit_model import FitModel

    wavel = np.linspace(1.0, 2.4, 100)
    model = get_spectrum(wavel, 200.0)
    error = 0.05 * model
    flux = model + error * np.random.default_rng(1).normal(size=wavel.size)

    database.add_object(
        "test",
        parallax=(50.0, 0.1),
        spectrum={"SPEC": (np.column_stack([wavel, flux, error]), None, 200.0)},
    )

    fit = FitModel(
        "test", "synthetic", bounds={"scaling_SPEC": (0.5, 1.5)}, inc_phot=False
    )

    for scaling in (0.8, 1.0, 1.2):
        chi2 = np.sum((flux - model / scaling) ** 2 / error**2)
        ln_like = -0.5 * (chi2 + np.sum(np.log(2.0 * np.pi * error**2)))

        assert get_lnlike(fit, scaling_SPEC=scaling) == pytest.approx(ln_like, abs=0.05)

import sys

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


def test_dynesty_ln_prob(database):
    """The stored log-likelihoods should belong to the stored samples."""

    from species.fit.fit_model import FitModel

    wavel = np.linspace(1.0, 2.4, 30)
    flux = get_spectrum(wavel, 200.0)

    database.add_object(
        "test",
        parallax=(50.0, 0.1),
        spectrum={"SPEC": (np.column_stack([wavel, flux, 0.1 * flux]), None, 200.0)},
    )

    bounds = {"teff": (1000.0, 2000.0), "logg": (4.0, 4.0), "radius": (0.5, 3.0)}
    fit = FitModel("test", "synthetic", bounds=bounds, inc_phot=False)
    fit.run_dynesty("test", n_live_points=30, evidence_tolerance=1.0, output="dynesty/")

    box = database.get_samples("test")

    for i in range(0, box.samples.shape[0], 50):
        param = dict(zip(box.parameters, box.samples[i]))
        assert get_lnlike(fit, **param) == pytest.approx(box.ln_prob[i], abs=1e-6)


def test_get_samples_random(database):
    """Randomly subsampled posterior draws should keep aligned ln_prob."""

    samples = np.column_stack(
        [
            np.linspace(1200.0, 1800.0, 50),
            np.full(50, 4.0),
            np.full(50, 1.2),
            np.full(50, 50.0),
        ]
    )
    ln_prob = -samples[:, 0]

    database.add_samples(
        sampler="dynesty",
        samples=samples,
        ln_prob=ln_prob,
        tag="test_rand",
        modelpar=["teff", "logg", "radius", "parallax"],
        bounds={"teff": (1000.0, 2000.0)},
        normal_prior={},
        fixed_param={},
        attr_dict={"model_type": "atmosphere", "model_name": "synthetic"},
    )

    box = database.get_samples("test_rand", random=10)

    assert box.samples.shape[0] == 10
    assert box.ln_prob.shape[0] == 10
    assert box.ln_prob == pytest.approx(-box.samples[:, 0])


def test_ultranest_without_mpi4py_and_ln_prob(database, monkeypatch):
    """run_ultranest should work without mpi4py and store aligned ln_prob."""

    from species.fit.fit_model import FitModel

    monkeypatch.setitem(sys.modules, "mpi4py", None)

    wavel = np.linspace(1.0, 2.4, 30)
    flux = get_spectrum(wavel, 200.0)

    database.add_object(
        "test",
        parallax=(50.0, 0.1),
        spectrum={"SPEC": (np.column_stack([wavel, flux, 0.1 * flux]), None, 200.0)},
    )

    bounds = {"teff": (1000.0, 2000.0), "logg": (4.0, 4.0), "radius": (0.5, 3.0)}
    fit = FitModel("test", "synthetic", bounds=bounds, inc_phot=False)
    fit.run_ultranest(
        "test_ultra",
        min_num_live_points=40,
        output="ultranest/",
        kwargs_ultranest={"show_status": False, "dlogz": 2.0, "min_ess": 100},
    )

    box = database.get_samples("test_ultra")

    for i in range(0, box.samples.shape[0], 50):
        param = dict(zip(box.parameters, box.samples[i]))
        assert get_lnlike(fit, **param) == pytest.approx(box.ln_prob[i], abs=1e-6)

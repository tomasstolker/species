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


def test_covariance_model_likelihood(database):
    """Compare GP covariance likelihood with the multivariate normal distribution."""

    from scipy.stats import multivariate_normal

    from species.fit.fit_model import FitModel

    wavel = np.linspace(1.0, 1.6, 39)
    model = get_spectrum(wavel, 100.0)
    error = 0.05 * model
    diff = error * np.random.default_rng(1).normal(size=wavel.size)

    database.add_object(
        "test",
        parallax=(50.0, 0.1),
        spectrum={"SPEC": (np.column_stack([wavel, model + diff, error]), None, 100.0)},
    )

    fit = FitModel(
        "test",
        "synthetic",
        bounds={"teff": (1000.0, 2000.0)},
        inc_phot=False,
        fit_corr=["SPEC"],
    )

    for amp in (0.0, 0.5, 0.9):
        corr = amp**2 * np.exp(-((wavel[:, None] - wavel) ** 2) / (2.0 * 0.04**2))
        corr += (1.0 - amp**2) * np.eye(wavel.size)

        ln_like = multivariate_normal(np.zeros(wavel.size), corr).logpdf(diff / error)
        ln_like -= np.sum(np.log(error))

        param = {"corr_len_SPEC": np.log10(0.04), "corr_amp_SPEC": amp}
        assert get_lnlike(fit, **param) == pytest.approx(ln_like, abs=0.05)


def test_get_residuals_covariance_and_summary(database, capsys):
    """get_residuals should use the error column and print residual min/max."""

    from species.util.fit_util import get_residuals

    wavel = np.linspace(1.0, 1.6, 39)
    model = get_spectrum(wavel, 100.0)
    error = 0.05 * model
    # Keep residuals strictly below the wavelength range [1.0, 1.6]
    diff = 0.2 * error * np.random.default_rng(1).normal(size=wavel.size)

    database.add_object(
        "test",
        parallax=(50.0, 0.1),
        spectrum={"SPEC": (np.column_stack([wavel, model + diff, error]), None, 100.0)},
    )

    for amp in (0.0, 0.5, 0.9):
        corr = amp**2 * np.exp(-((wavel[:, None] - wavel) ** 2) / (2.0 * 0.04**2))
        corr += (1.0 - amp**2) * np.eye(wavel.size)
        param = {"corr_len_SPEC": np.log10(0.04), "corr_amp_SPEC": amp}

        capsys.readouterr()
        res_box = get_residuals(
            {**PARAM, **param},
            database.get_object("test", inc_phot=False),
            model_name="synthetic",
            inc_phot=False,
        )
        out = capsys.readouterr().out

        chi2 = (diff / error) @ np.linalg.inv(corr) @ (diff / error)
        assert res_box.chi2 == pytest.approx(chi2, rel=1e-2)

        res_vals = res_box.spectrum["SPEC"][:, 1]
        expected_line = (
            f"   - SPEC: min = {np.nanmin(res_vals):.2f}, "
            f"max = {np.nanmax(res_vals):.2f}"
        )
        assert expected_line in out

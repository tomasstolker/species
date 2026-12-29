"""
Utility functions for running the unit tests.
"""

import os

from numbers import Real

import h5py
import numpy as np

from beartype import beartype

from species.read.read_planck import ReadPlanck
from species.util.spec_util import create_wavelengths


@beartype
def create_config(test_path: str) -> None:
    """
    Function for creating a configuration file in the test folder.

    Parameters
    ----------
    test_path : str
        Folder where the unit tests are located.

    Returns
    -------
    NoneType
        None
    """

    config_file = os.path.join(test_path, "species_config.ini")
    database_file = os.path.join(test_path, "species_database.hdf5")
    data_folder = os.path.join(test_path, "data/")

    with open(config_file, "w", encoding="utf-8") as config:
        config.write("[species]\n")
        config.write(f"database = {database_file}\n")
        config.write(f"data_folder = {data_folder}\n")
        config.write("vega_mag = 0.03")


@beartype
def create_synthetic_database(test_path: str, wavel_sampling: Real = 2000.0) -> None:
    """
    Function for creating a database with synthetic filter profiles,
    a Vega-like spectrum, and a small grid of analytic model spectra
    (tag: 'synthetic'), such that tests do not require any downloads.

    Parameters
    ----------
    test_path : str
        Folder where the configuration file and database are created.
    wavel_sampling : float
        Wavelength sampling of the model spectra.

    Returns
    -------
    NoneType
        None
    """

    create_config(test_path)

    os.makedirs(os.path.join(test_path, "data/"), exist_ok=True)

    with h5py.File(os.path.join(test_path, "species_database.hdf5"), "w") as hdf5_file:
        for filter_name, wavel_min, wavel_max in (
            ("Test/Cam.J", 1.15, 1.35),
            ("Test/Cam.H", 1.5, 1.8),
            ("Test/Cam.K", 2.0, 2.35),
        ):
            wavel = np.linspace(wavel_min, wavel_max, 60)
            dist = np.minimum(wavel - wavel_min, wavel_max - wavel)
            transm = np.clip(10.0 * dist / (wavel_max - wavel_min), 0.0, 1.0)

            dset = hdf5_file.create_dataset(
                f"filters/{filter_name}", data=np.column_stack([wavel, transm])
            )
            dset.attrs["det_type"] = "photon"

        wavel = np.geomspace(0.3, 30.0, 20000)
        flux = ReadPlanck.planck(wavel, 9600.0, 6.8e-17)

        hdf5_file.create_dataset(
            "spectra/calibration/vega", data=np.vstack([wavel, flux, 0.01 * flux])
        )

        wavel = create_wavelengths((0.5, 5.0), wavel_sampling)
        teff = np.arange(1000.0, 2001.0, 200.0)
        logg = np.array([3.0, 4.0, 5.0])
        flux = np.zeros((teff.size, logg.size, wavel.size))

        for i, teff_item in enumerate(teff):
            for j, logg_item in enumerate(logg):
                bands = 0.3 * np.sin(2.0 * np.pi * wavel / 0.35 + logg_item)
                bands *= 1.0 - (teff_item - 1000.0) / 3000.0
                flux[i, j] = ReadPlanck.planck(wavel, teff_item, 1.0) * (1.0 + bands)

        group = hdf5_file.create_group("models/synthetic")
        group.attrs["n_param"] = 2
        group.attrs["parameter0"] = "teff"
        group.attrs["parameter1"] = "logg"
        group.create_dataset("teff", data=teff)
        group.create_dataset("logg", data=logg)
        group.create_dataset("wavelength", data=wavel)
        group.create_dataset("flux", data=flux)

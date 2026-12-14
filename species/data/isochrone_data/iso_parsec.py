"""Add PARSEC v1.2S isochrones to the database."""

from pathlib import Path

import h5py
import numpy as np
import pooch

from beartype import beartype

from species.core import constants


@beartype
def add_parsec(database: h5py._hl.files.File, input_path: str) -> None:
    """
    Add PARSEC v1.2S isochrones to the database.

    Parameters
    ----------
    database : h5py._hl.files.File
        Database.
    input_path : str
        Folder where the isochrone file is cached.
    """

    iso_tag = "parsec"

    url = "https://home.strw.leidenuniv.nl/~stolker/species/parsec_evolution.dat"
    known_hash = "dee0a1ec07dc2fdca71cc453f9bd805cc7e60379ea0fe23be995a8ee35405524"

    input_file = url.rsplit("/", maxsplit=1)[-1]
    data_file = Path(input_path) / input_file

    if data_file.exists():
        actual_hash = pooch.file_hash(data_file)

        if actual_hash != known_hash:
            raise ValueError(
                f"SHA-256 mismatch for {data_file}. "
                f"Expected {known_hash}, got {actual_hash}."
            )

    else:
        print()
        pooch.retrieve(
            url=url,
            known_hash=known_hash,
            fname=input_file,
            path=input_path,
            progressbar=True,
        )

    # CMD columns: logAge, current Mass, logL, logTe, and logg

    iso_data = np.loadtxt(
        data_file,
        comments="#",
        usecols=(2, 5, 6, 7, 8),
        ndmin=2,
    )

    valid = np.all(np.isfinite(iso_data), axis=1)
    valid &= iso_data[:, 2] != -9.999
    valid &= iso_data[:, 1] > 0.0

    log_age, mass, log_lum, log_teff, log_g = iso_data[valid].T

    age = 1e-6 * 10.0**log_age  # (Myr)
    mass = mass * constants.M_SUN / constants.M_JUP  # (Mjup)
    teff = 10.0**log_teff  # (K)

    # The CMD v1.2S export has no radius column
    # Use L = 4*pi*R^2*sigma*T^4

    radius = (
        np.sqrt(
            10.0**log_lum
            * constants.L_SUN
            / (4.0 * np.pi * constants.SIGMA_SB * teff**4)
        )
        / constants.R_JUP
    )  # (Rjup)

    print("Adding isochrones: PARSEC v1.2S...", end="", flush=True)

    database.create_dataset(f"isochrones/{iso_tag}/mass", data=mass)
    dset = database.create_dataset(f"isochrones/{iso_tag}/age", data=age)
    database.create_dataset(f"isochrones/{iso_tag}/teff", data=teff)
    database.create_dataset(f"isochrones/{iso_tag}/log_lum", data=log_lum)
    database.create_dataset(f"isochrones/{iso_tag}/radius", data=radius)
    database.create_dataset(f"isochrones/{iso_tag}/log_g", data=log_g)

    dset.attrs["model"] = iso_tag

    print(" [DONE]")
    print(f"Database tag: {iso_tag}")

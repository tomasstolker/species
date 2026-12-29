import h5py
import pytest

from species.data.misc_data.accretion_data import add_accretion_relation


def test_hydrogen_wavelengths(tmp_path):
    """Compare with the vacuum wavelengths from NIST."""

    with h5py.File(tmp_path / "test.hdf5", "w") as hdf5_file:
        add_accretion_relation(str(tmp_path), hdf5_file)

        names = [item.decode() for item in hdf5_file["accretion/hydrogen_lines"][:]]
        wavel = dict(zip(names, hdf5_file["accretion/wavelengths"][:]))

    # Tolerance of 5 km/s because the fine structure is not included
    assert wavel["Ha"] == pytest.approx(0.6564614, rel=2e-5, abs=0.0)
    assert wavel["Pab"] == pytest.approx(1.2821590, rel=2e-5, abs=0.0)
    assert wavel["Brg"] == pytest.approx(2.1661210, rel=2e-5, abs=0.0)

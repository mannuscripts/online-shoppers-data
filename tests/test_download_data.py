"""download_data.py, with a local ZIP file in place of the one from UCI."""

import zipfile

import pytest

import download_data


@pytest.fixture
def folder(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / "uci.zip", "w") as file:
        file.writestr("online_shoppers_intention.csv", "new data")
    monkeypatch.setattr(download_data, "URL", (tmp_path / "uci.zip").as_uri())
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_csv_is_saved_and_the_zip_is_removed(folder):
    download_data.main()

    assert [path.name for path in (folder / "data").iterdir()] == ["online_shoppers_intention.csv"]
    assert (folder / "data" / "online_shoppers_intention.csv").read_text() == "new data"


def test_damaged_zip_does_not_erase_the_csv(folder):
    csv = folder / "data" / "online_shoppers_intention.csv"
    csv.parent.mkdir()
    csv.write_text("good data")
    damaged = (folder / "uci.zip").read_bytes().replace(b"new data", b"bad data")
    (folder / "uci.zip").write_bytes(damaged)

    with pytest.raises(zipfile.BadZipFile):
        download_data.main()

    assert csv.read_text() == "good data"

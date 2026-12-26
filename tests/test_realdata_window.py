import sqlite3

import pytest

from tests.test_realdata_muscat_db import _datasets, db_frames, opening_window


def test_opening_window_starts_with_the_first_science_exposure(tmp_path, monkeypatch):
    monkeypatch.delenv("PROSE_REALDATA_ONLY", raising=False)
    dataset = _datasets()[0]
    db = tmp_path / "frames.db"
    monkeypatch.setenv("PROSE_MUSCAT_DB", str(db))
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE frames (filename, object, jd_start REAL, exptime REAL, "
            "airmass REAL, instrument, obsdate, filter)"
        )
        for filename, start, duration in [
            ("last", 4, 60),
            ("acquisition", 1, 2),
            ("second", 3, 60),
            ("first", 2, 60),
        ]:
            conn.execute(
                "INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    filename,
                    dataset.target_name,
                    start,
                    duration,
                    1.1,
                    dataset.data_dir.parent.name.lower(),
                    dataset.data_dir.name,
                    dataset.bands[0],
                ),
            )

    science = db_frames(dataset, dataset.bands[0])
    assert opening_window(science, 2).filename.tolist() == ["first", "second"]
    assert opening_window(science, 100).filename.tolist() == ["first", "second", "last"]
    with pytest.raises(pytest.UsageError, match="positive"):
        opening_window(science, 0)

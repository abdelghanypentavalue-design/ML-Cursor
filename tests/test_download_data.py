from __future__ import annotations

import pytest

from src.download_data import ensure_raw_data


def test_ensure_raw_data_skip_raises_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr("src.download_data.RAW_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing raw CSV"):
        ensure_raw_data(skip_download=True)

import zipfile

import pytest

import src.ingest as ingest_mod
from src.ingest import REMOTE_CSV, ingest, validate_dataset
from tests.conftest import make_students


def _boom(*_a, **_k):
    raise ConnectionError("sin red (simulado)")


def _write_zip(path, df):
    csv = path.parent / REMOTE_CSV
    df.to_csv(csv, index=False)
    with zipfile.ZipFile(path, "w") as zf:
        zf.write(csv, arcname=REMOTE_CSV)
    return path


def test_validate_rejects_missing_columns(tmp_path):
    p = tmp_path / "bad.csv"
    make_students().drop(columns=["dropout"]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Faltan columnas"):
        validate_dataset(p)


def test_ingest_uses_valid_cache_without_network(tmp_path, monkeypatch):
    dest = tmp_path / "dataset.csv"
    make_students().to_csv(dest, index=False)
    monkeypatch.setattr(ingest_mod, "_download_from_kaggle", _boom)
    assert ingest(dest=dest) == dest


def test_ingest_falls_back_to_local_zip_when_download_fails(tmp_path, monkeypatch):
    zip_path = _write_zip(tmp_path / "archive.zip", make_students())
    monkeypatch.setattr(ingest_mod, "_download_from_kaggle", _boom)
    monkeypatch.setattr(ingest_mod, "FALLBACK_ZIP", zip_path)
    dest = tmp_path / "out" / "dataset.csv"
    assert ingest(dest=dest).exists()


def test_ingest_offline_flag_skips_download(tmp_path, monkeypatch):
    zip_path = _write_zip(tmp_path / "archive.zip", make_students())
    called = []
    monkeypatch.setattr(ingest_mod, "_download_from_kaggle", lambda *_a, **_k: called.append(1))
    monkeypatch.setattr(ingest_mod, "FALLBACK_ZIP", zip_path)
    monkeypatch.setenv("INGEST_OFFLINE", "1")
    ingest(dest=tmp_path / "d.csv")
    assert called == []


def test_ingest_raises_clear_error_without_any_source(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_mod, "_download_from_kaggle", _boom)
    monkeypatch.setattr(ingest_mod, "FALLBACK_ZIP", tmp_path / "no_existe.zip")
    with pytest.raises(FileNotFoundError, match="kaggle.com/datasets"):
        ingest(dest=tmp_path / "d.csv")


def test_strict_hash_detects_a_different_dataset_version(tmp_path, monkeypatch):
    zip_path = _write_zip(tmp_path / "archive.zip", make_students())
    monkeypatch.setattr(ingest_mod, "_download_from_kaggle", _boom)
    monkeypatch.setattr(ingest_mod, "FALLBACK_ZIP", zip_path)
    with pytest.raises(ValueError, match="difiere"):
        ingest(dest=tmp_path / "d.csv", strict_hash=True)

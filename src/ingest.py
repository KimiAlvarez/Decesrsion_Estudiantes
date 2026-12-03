"""Fase 2 - Ingesta automatizada y reproducible del dataset.

Flujo de ``ingest()``:
    1. Si ``data/dataset.csv`` ya existe y es valido -> se usa como cache (sin red).
    2. Si no, se descarga desde Kaggle con ``kagglehub`` (sin pasos manuales).
    3. Si no hay red/credenciales, se extrae del ``archive.zip`` local (respaldo offline).
    4. En todos los casos se valida el esquema, el numero de filas y se compara el
       hash SHA-256 con el de la version usada en el informe.

Fuente: https://www.kaggle.com/datasets/vedauv/student-dropout-and-academic-success-12k
Licencia: CC0 (dominio publico). Dataset sintetico (12.000 estudiantes, 23 columnas).

Uso:
    from src.ingest import ingest
    csv_path = ingest()            # descarga o reutiliza la cache
    csv_path = ingest(force=True)  # fuerza una nueva descarga

Variables de entorno:
    INGEST_OFFLINE=1   omite la descarga y usa solo la cache / el zip local.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import DATA_PATH, ROOT

log = logging.getLogger(__name__)

KAGGLE_HANDLE = "vedauv/student-dropout-and-academic-success-12k"
SOURCE_URL = f"https://www.kaggle.com/datasets/{KAGGLE_HANDLE}"
REMOTE_CSV = "student_dropout.csv"
FALLBACK_ZIP = ROOT / "archive.zip"

EXPECTED_ROWS = 12_000
EXPECTED_SHA256 = "ecc2b3790322d69115617bded4ddabf8d0c30540239cc91e2ff1f9fd66001887"
REQUIRED_COLUMNS = {
    "student_id", "age_at_enrollment", "gender", "international", "first_generation",
    "scholarship", "program", "high_school_gpa", "admission_score", "attendance_pct",
    "study_hours_week", "part_time_job_hours", "lms_logins_week", "ai_tool_hours_week",
    "stress_index", "commute_km", "financial_aid_usd_k", "tuition_debt", "sem1_gpa",
    "sem1_credits_passed_pct", "sem2_gpa", "final_gpa", "dropout",
}


def sha256_of(path: Path) -> str:
    """Hash SHA-256 de un archivo (lectura por bloques)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset(path: Path) -> dict:
    """Valida esquema, filas y valores del objetivo. Lanza ValueError si algo no cuadra."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en {path.name}: {sorted(missing)}")
    if len(df) < 1000:
        raise ValueError(f"{path.name} tiene solo {len(df)} filas; se esperaban ~{EXPECTED_ROWS}.")
    if not set(df["dropout"].dropna().unique()).issubset({0, 1}):
        raise ValueError("La columna 'dropout' debe ser binaria (0/1).")
    return {"rows": len(df), "cols": df.shape[1], "nulls": int(df.isna().sum().sum())}


def _atomic_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest)


def _download_from_kaggle(dest: Path) -> None:
    import kagglehub  # import diferido: solo se necesita si hay descarga

    folder = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    matches = sorted(folder.rglob(REMOTE_CSV))
    if not matches:
        raise FileNotFoundError(f"{REMOTE_CSV} no esta en lo descargado ({folder}).")
    _atomic_copy(matches[0], dest)


def _extract_from_zip(zip_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(REMOTE_CSV)]
        if not names:
            raise FileNotFoundError(f"{REMOTE_CSV} no esta dentro de {zip_path.name}.")
        with tempfile.TemporaryDirectory() as tmp:
            extracted = Path(zf.extract(names[0], tmp))
            _atomic_copy(extracted, dest)


def _check_hash(dest: Path, strict_hash: bool) -> None:
    digest = sha256_of(dest)
    if digest == EXPECTED_SHA256:
        log.info("Hash SHA-256 verificado (coincide con la version del informe).")
        return
    msg = (f"El hash de {dest.name} ({digest[:12]}...) difiere del esperado "
           f"({EXPECTED_SHA256[:12]}...): el dataset de Kaggle pudo actualizarse.")
    if strict_hash:
        raise ValueError(msg)
    log.warning(msg)


def ingest(dest: Optional[Path] = None, force: bool = False, strict_hash: bool = False) -> Path:
    """Obtiene el dataset de forma automatica y devuelve la ruta del CSV local."""
    dest = Path(dest) if dest is not None else DATA_PATH
    offline = os.environ.get("INGEST_OFFLINE", "").strip() in {"1", "true", "True"}

    if dest.exists() and not force:
        try:
            info = validate_dataset(dest)
            log.info("Usando cache %s (%d filas, %d columnas).", dest, info["rows"], info["cols"])
            _check_hash(dest, strict_hash)
            return dest
        except ValueError as exc:
            log.warning("Cache invalida (%s); se vuelve a obtener el dato.", exc)

    obtained = False
    if not offline:
        try:
            log.info("Descargando desde Kaggle: %s", SOURCE_URL)
            _download_from_kaggle(dest)
            obtained = True
        except Exception as exc:  # red, credenciales, kagglehub ausente...
            log.warning("Descarga desde Kaggle no disponible (%s: %s).", type(exc).__name__, exc)

    if not obtained and FALLBACK_ZIP.exists():
        log.info("Usando respaldo local: %s", FALLBACK_ZIP.name)
        _extract_from_zip(FALLBACK_ZIP, dest)
        obtained = True

    if not obtained:
        raise FileNotFoundError(
            "No se pudo obtener el dataset. Opciones: (1) conectarse a internet y, si Kaggle lo "
            f"pide, configurar credenciales; (2) descargar manualmente {SOURCE_URL} y dejar "
            f"'{REMOTE_CSV}' como {dest}."
        )

    info = validate_dataset(dest)
    log.info("Dataset listo en %s (%d filas, %d columnas, %d nulos).",
             dest, info["rows"], info["cols"], info["nulls"])
    _check_hash(dest, strict_hash)
    return dest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    print(ingest())

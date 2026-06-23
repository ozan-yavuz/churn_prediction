from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile


REQUIRED_DATA_FILES = (
    "transaction_data.csv",
    "hh_demographic.csv",
    "product.csv",
)


def ensure_data_available(project_root: Path | None = None) -> None:
    root = Path(__file__).resolve().parent if project_root is None else Path(project_root)
    data_dir = root / "data"
    archive_path = root / "artifacts" / "bundled_data" / "retail_churn_data.zip"

    if all((data_dir / name).exists() for name in REQUIRED_DATA_FILES):
        return

    if not archive_path.exists():
        raise FileNotFoundError(f"Missing data archive: {archive_path}")

    data_dir.mkdir(parents=True, exist_ok=True)

    with ZipFile(archive_path) as archive:
        archive.extractall(data_dir)

    missing = [name for name in REQUIRED_DATA_FILES if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing extracted data files: {missing}")


def file_sha256(path: Path) -> str:
    digest = sha256()
    with open(path, "rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_files_match(left_dir: Path, right_dir: Path) -> dict[str, bool]:
    left_dir = Path(left_dir)
    right_dir = Path(right_dir)
    return {
        name: file_sha256(left_dir / name) == file_sha256(right_dir / name)
        for name in REQUIRED_DATA_FILES
    }

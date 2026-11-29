from __future__ import annotations

import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

RAW_DIR = Path("data/raw")
CSIC_DIR = RAW_DIR / "csic2010"
SRBH_DIR = RAW_DIR / "srbh2020"

CSIC_URLS = {
    "normalTrafficTraining.txt": [
        "https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets/csic_2010/normalTrafficTraining.txt",
        "https://raw.githubusercontent.com/Monkey-D-Groot/Machine-Learning-on-CSIC-2010/master/normalTrafficTraining.txt",
    ],
    "normalTrafficTest.txt": [
        "https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets/csic_2010/normalTrafficTest.txt",
    ],
    "anomalousTrafficTest.txt": [
        "https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets/csic_2010/anomalousTrafficTest.txt",
        "https://raw.githubusercontent.com/Monkey-D-Groot/Machine-Learning-on-CSIC-2010/master/anomalousTrafficTest.txt",
    ],
}

DATAVERSE_API = "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/OGOIXX"
_HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) capstone-ml/0.1"}


def _download_file(url: str, dest: Path, timeout: int = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout, headers=_HTTP_HEADERS) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with tmp_dest.open("wb") as fh, tqdm(
            total=total or None, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)
                    bar.update(len(chunk))
    tmp_dest.replace(dest)


def download_csic2010(out_dir: Path = CSIC_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for filename, urls in CSIC_URLS.items():
        dest = out_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {dest} already exists ({dest.stat().st_size} bytes)")
            saved.append(dest)
            continue
        last_err: Exception | None = None
        for url in urls:
            try:
                _download_file(url, dest)
                saved.append(dest)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"[warn] failed {url}: {exc}")
        if last_err is not None:
            raise RuntimeError(f"Could not download CSIC 2010 file {filename}: {last_err}")
    return saved


def download_srbh2020(out_dir: Path = SRBH_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_csvs = list(out_dir.glob("*.csv"))
    if existing_csvs:
        print(f"[skip] SR-BH 2020 CSV already present: {[p.name for p in existing_csvs]}")
        return existing_csvs

    resp = requests.get(DATAVERSE_API, timeout=60, headers=_HTTP_HEADERS)
    resp.raise_for_status()
    payload = resp.json()
    files = payload["data"]["latestVersion"]["files"]
    print(f"[info] SR-BH 2020 Dataverse files: {[f['dataFile']['filename'] for f in files]}")

    downloaded: list[Path] = []
    for entry in files:
        df_info = entry["dataFile"]
        fname = df_info["filename"]
        file_id = df_info["id"]
        lower = fname.lower()
        if not (lower.endswith(".csv") or lower.endswith(".zip") or lower.endswith(".tab") or lower.endswith(".gz")):
            continue
        dest = out_dir / fname
        if not dest.exists() or dest.stat().st_size == 0:
            dl_url = f"https://dataverse.harvard.edu/api/access/datafile/{file_id}?format=original"
            _download_file(dl_url, dest, timeout=180)
        if lower.endswith(".zip"):
            with zipfile.ZipFile(dest, "r") as zf:
                zf.extractall(out_dir)
            downloaded.extend(out_dir.glob("*.csv"))
        else:
            downloaded.append(dest)

    if not downloaded:
        raise RuntimeError("No CSV/ZIP/TAB dataset files found in SR-BH 2020 Dataverse record.")
    return downloaded


def main() -> None:
    csic_files = download_csic2010()
    srbh_files = download_srbh2020()
    print("CSIC files:", [str(p) for p in csic_files])
    print("SR-BH files:", [str(p) for p in srbh_files])


if __name__ == "__main__":
    main()

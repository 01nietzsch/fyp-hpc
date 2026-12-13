"""Create a clean, checksummed student archive; refuse any trained MACE weights."""
import hashlib
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent


def main():
    files=[p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name!="checksums.json"]
    for p in files:
        if p.suffix in (".model",".pt") or p.is_symlink():
            raise ValueError(f"No trained MACE models or external symlinks in student release: {p}")
    checksums={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    (HERE/"checksums.json").write_text(json.dumps(checksums,indent=2)+"\n")
    destination=HERE.with_suffix(".tar.gz")
    with tarfile.open(destination,"w:gz") as archive:
        for p in sorted(files+[HERE/"checksums.json"]):
            archive.add(p,arcname=str(Path(HERE.name)/p.relative_to(HERE)),recursive=False)
    print(f"{destination}: {destination.stat().st_size/1024**2:.1f} MiB, {len(files)+1} files")


if __name__ == "__main__":
    main()

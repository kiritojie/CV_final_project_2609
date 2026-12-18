"""Package only the curated instructor copy. No downloads or uploads."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
LIMIT = 50_000_000
EXCLUDED = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints",
            ".env", ".idea", ".vscode", "private", "cs460", "00_chat", "06_mac"}


def collect(source: Path) -> list[Path]:
    if not source.is_dir() or source.is_symlink() or source.is_junction():
        raise ValueError("Prepare a local submission/ folder first. See SUBMISSION.md.")
    files = []
    for path in sorted(source.rglob("*")):
        name = path.name.lower()
        if (path.is_symlink() or path.is_junction() or name in EXCLUDED
                or name.startswith(".env.") or name.endswith((".key", ".pem", ".pyc"))):
            raise ValueError(f"Remove this private or generated item first: {path}")
        if path.is_file():
            files.append(path.relative_to(source))
    if Path("README.md") not in files or not (source / "README.md").read_bytes().strip():
        raise ValueError("Add the instructor README.md at the top level of submission/.")
    if not any(p.suffix.lower() == ".pdf" and (source / p).stat().st_size for p in files):
        raise ValueError("Include the English report PDF.")
    return files


def build(root: Path = ROOT, review: bool = False, review_name: str = "v2") -> Path:
    source = root / "submission"
    files = [p for p in collect(source) if p != Path("SHA256SUMS.txt")]
    filename = f"ViewFusion_{review_name}_review.zip" if review else "CS460_Final_Project.zip"
    out = root / "dist" / filename
    out.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        draft = Path(temp) / out.name
        with ZipFile(draft, "w", compression=ZIP_DEFLATED) as archive:
            for relative in files:
                print(relative.as_posix())
                archive.write(source / relative, relative.as_posix())
        # Reopen to hash the actual ZIP entries with their portable path names.
        with ZipFile(draft, "a", compression=ZIP_DEFLATED) as archive:
            checksums = []
            for name in archive.namelist():
                with archive.open(name) as stored:
                    digest = hashlib.file_digest(stored, "sha256").hexdigest()
                checksums.append(digest + "  " + name)
            archive.writestr("SHA256SUMS.txt", "\n".join(checksums) + "\n")
        size = draft.stat().st_size
        if size > LIMIT:
            raise ValueError(f"ZIP is {size:,} bytes. Limit is {LIMIT:,}. See SUBMISSION.md.")
        with ZipFile(draft) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP integrity check failed.")
        draft.replace(out)
    print(f"Built {out.name} with {len(files) + 1} files and {size:,} bytes in dist/.")
    print("Extract it and follow the instructor README to verify the run and figures.")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", action="store_true", help="Keep a draft separate from the hand-in")
    args = parser.parse_args()
    try:
        build(review=args.review)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Packaging stopped. {error}") from error

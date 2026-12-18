"""Optional resumable download for the two official files used by ViewFusion."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen


DATA = Path(__file__).resolve().parents[1] / "data"
BLOCK = 4 * 1024 * 1024


def get_block(url, start, size):
    end = min(start + BLOCK, size) - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=60) as response:
                expected = f"bytes {start}-{end}/{size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Server did not return the requested range. Try a direct download.")
                content = response.read()
                if len(content) == end - start + 1:
                    return content
                raise OSError("Incomplete block")
        except (OSError, HTTPException):
            if attempt == 4:
                raise
            time.sleep(2 + attempt)


def check(path, digest):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}. Check the file before retrying.")


def download(path, url, size, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(path, digest)
        print("Verified", path.name)
        return
    temp = path.with_suffix(".resume")
    start = temp.stat().st_size if temp.exists() else 0
    # Write completed blocks in order so the next attempt can resume at the file end.
    with temp.open("ab") as file, ThreadPoolExecutor(4) as pool:
        offsets = range(start, size, BLOCK)
        for i, block in enumerate(pool.map(lambda offset: get_block(url, offset, size), offsets)):
            file.write(block)
            if i % 8 == 0 or file.tell() == size:
                print(path.name, f"{file.tell()/size:.0%}", flush=True)
    check(temp, digest)
    temp.replace(path)
    print("Verified", path.name)


if __name__ == "__main__":
    download(DATA / "ModelNet10.zip",
             "https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip",
             473402300, "9d8679435fc07d1d26f13009878db164a7aa8ea5e7ea3c8880e42794b7307d51")
    download(DATA / "torch/hub/checkpoints/resnet18-f37072fd.pth",
             "https://download.pytorch.org/models/resnet18-f37072fd.pth",
             46830571, "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec")

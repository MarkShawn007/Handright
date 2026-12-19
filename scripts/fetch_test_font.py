# coding: utf-8
"""Install the pinned OFL test fixture without changing system fonts."""
import hashlib
from pathlib import Path
import subprocess

BASE = ("https://raw.githubusercontent.com/lxgw/LxgwWenKai/"
        "f4cc16fa07f7d115135d203065e711d43c3076d3/")
FILES = {
    "OFL.txt":
        "1a25e35da1031c6c3436fde545bb9cb5aca954e9873afe510c834b8b79bd21a0",
    "fonts/TTF/LXGWWenKai-Regular.ttf":
        "2d73eea94ad808999d90c0000c239a84a33b09d4bc6ab6c5b8bbf1eda8a7fc8b",
}


def main() -> None:
    target = Path(__file__).resolve().parents[1] / "tests" / "fonts"
    target.mkdir(exist_ok=True)
    for source, digest in FILES.items():
        path = target / Path(source).name
        if path.exists():
            data = path.read_bytes()
        else:
            data = subprocess.check_output([
                "curl", "--fail", "--silent", "--show-error", "--location",
                "--retry", "3", "--max-time", "120", BASE + source,
            ])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path} from {BASE + source}")
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        print(f"Verified {path}")


if __name__ == "__main__":
    main()

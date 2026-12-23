"""Gom code và tài liệu Kaggle cần vào kaggle_graph/output/upload.zip. Không bao giờ có .env."""
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def files():
    code = [f for f in (ROOT / "src").rglob("*") if f.suffix in (".py", ".yaml", ".css", ".js")]
    return sorted(code) + sorted((ROOT / "data").glob("*.md"))


def main(target=HERE / "output" / "upload.zip"):
    chosen = files()
    if not any(f.suffix == ".md" for f in chosen):
        print("LỖI: không có file .md nào trong data/", file=sys.stderr)
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in chosen:
            z.write(f, Path("graphrag") / f.relative_to(ROOT))
    print(f"{target}: {len(chosen)} file, {target.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

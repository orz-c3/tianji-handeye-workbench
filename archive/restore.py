"""List the ZIPs required for a historical path, or restore that path locally."""

import argparse
import csv
import hashlib
import io
from collections import Counter
from contextlib import ExitStack
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile


def safe_path(root, name):
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or ".." in path.parts
            or "\\" in name or PureWindowsPath(name).drive or ":" in name):
        raise ValueError(f"索引路径无效：{name}")
    result = root.joinpath(*path.parts).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"索引路径超出目标目录：{name}")
    return result


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path, default=Path.cwd(),
                        help="包含 catalog.zip 和已下载分卷的目录")
    parser.add_argument("--prefix", default="", help="原始相对文件或目录，例如 datasets/isaac")
    parser.add_argument("--output", type=Path, help="写入目标目录；省略时仅显示所需下载")
    args = parser.parse_args()
    parts = args.parts.resolve()
    prefix = args.prefix.replace("\\", "/").strip("/")
    with ZipFile(parts / "catalog.zip") as catalog, catalog.open("files.tsv") as stream:
        rows = [
            row for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8"), delimiter="\t")
            if not prefix or row["path"] == prefix or row["path"].startswith(prefix + "/")
        ]
    if not rows:
        parser.error(f"索引中找不到 {prefix}")
    needed = Counter(row["archive"] for row in rows)
    for name, count in sorted(needed.items()):
        print(f"{name}\t{count:,} 个路径")
    print(f"恢复大小 {sum(int(row['bytes']) for row in rows):,} 字节")
    if args.output is None:
        return

    root = args.output.resolve()
    with ExitStack() as stack:
        archives = {name: stack.enter_context(ZipFile(safe_path(parts, name))) for name in needed}
        for row in rows:
            target = safe_path(root, row["path"])
            if target.exists():
                with target.open("rb") as existing:
                    if hashlib.file_digest(existing, "sha256").hexdigest() == row["sha256"]:
                        continue
                raise FileExistsError(f"目标已存在且内容不同：{target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archives[row["archive"]].open(row["member"]) as source:
                data = source.read()
            if len(data) != int(row["bytes"]) or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"内容校验失败：{row['path']}")
            with NamedTemporaryFile(dir=target.parent, delete=False) as pending:
                temporary = Path(pending.name)
                try:
                    pending.write(data)
                    pending.close()
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
    print(f"已校验并恢复 {len(rows):,} 个文件至 {root}")


if __name__ == "__main__":
    run()

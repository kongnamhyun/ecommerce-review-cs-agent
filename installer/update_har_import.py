"""Replace the known v2 HAR importer in an existing Windows installation."""

import argparse
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
OLD_SHA = "b6f80ff1ff580d9ff87480f9642506d353612a2f42a6d83ab5d78107a6186fdf"
NEW_SHA = "323c3e44fda14476795f515b967262e49e8a07c917b93e4f8ada4d35c8aca116"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def update(app_dir):
    exe = app_dir / "Windows-Review-Tool.exe"
    target = app_dir / "_internal" / "scripts" / "har_import.py"
    if not exe.is_file() or not target.is_file():
        raise ValueError(f"설치된 HAR 지원 앱을 찾지 못했습니다: {app_dir}")
    with exe.open("rb") as stream:
        if stream.read(2) != b"MZ":
            raise ValueError(f"Windows 실행 파일을 확인할 수 없습니다: {exe}")

    old = target.read_bytes()
    if digest(old) == NEW_SHA:
        return
    if digest(old) != OLD_SHA:
        raise ValueError(f"이 업데이트가 지원하는 v2 파일과 다릅니다: {target}")
    new = (ROOT / "payload" / "har_import.py").read_bytes()
    if digest(new) != NEW_SHA:
        raise ValueError("업데이트 파일을 확인할 수 없습니다. ZIP 전체를 새 폴더에 다시 풀어 주세요.")

    backup = ROOT / "har_import-v2-backup.py.bak"
    try:
        with backup.open("xb") as stream:
            stream.write(old)
    except FileExistsError:
        if backup.read_bytes() != old:
            raise ValueError(f"백업 파일이 다릅니다. ZIP을 새 폴더에 풀어 다시 시도해 주세요: {backup}")

    with TemporaryDirectory(prefix="har-fix-", dir=target.parent) as work:
        staged = Path(work) / target.name
        staged.write_bytes(new)
        staged.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-dir", type=Path, help="Installed app folder, if different from the default")
    args = parser.parse_args()
    try:
        if os.name != "nt":
            raise ValueError("Windows에서 실행해 주세요.")
        app_dir = args.app_dir or Path(os.environ["LOCALAPPDATA"]) / "Programs" / "ReviewTool"
        update(app_dir.resolve())
    except (OSError, ValueError, KeyError) as error:
        print(f"UPDATE FAILED: {error}", file=sys.stderr)
        return 1
    print("UPDATE OK: 시작 메뉴에서 앱을 다시 열고 같은 HAR 파일을 선택해 주세요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

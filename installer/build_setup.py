"""Compile an installer from the verified Windows EXE, without rebuilding it."""

import argparse
import base64
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback


ROOT = Path(__file__).resolve().parent
EXE = "Windows-Review-Tool.exe"
PATCHES = {
    "desktop_review/app.py": "25e4ca2cb553e6158c13373d7ddd5c8cef6aea85853b0828725165ee6ec09810",
    "scripts/export_delivery_report.py": "1443f0f7ea24a54ac2acb996fab0665e10793ab38d200be7138b6a509a3afaf4",
    "scripts/run_product_report.py": "5f387e8a86c1a5d69318a7320adac9f829e6000b82446a8e2a01e083b691de57",
    "scripts/har_import.py": None,
}
MODEL_SHA = "2d9a3d6e3a12cd8e487a4e54379717f35e71cf37cf885e7ff811003113fa6a4d"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_source(bundle):
    internal = bundle / "_internal"
    try:
        with (bundle / EXE).open("rb") as stream:
            if stream.read(2) != b"MZ":
                raise ValueError("The selected folder does not contain the Windows EXE.")
        for name, expected in PATCHES.items():
            path = internal / name
            if expected is None:
                if path.exists():
                    raise ValueError(f"This source already contains a HAR importer: {path}")
            elif digest(path) != expected:
                raise ValueError(f"Unexpected app revision: {path}")
        if digest(internal / "scripts/product_report_koelectra.py") != MODEL_SHA:
            raise ValueError("The selected app is missing the verified low-memory model loader.")
    except FileNotFoundError as error:
        raise ValueError(f"Select the verified SaveFix app folder (EXE and _internal): {bundle}") from error


def find_compiler(explicit):
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"The specified ISCC.exe does not exist: {explicit}")
        return explicit.resolve(strict=True)

    editions = ("Inno Setup 7", "Inno Setup 7 (32-bit)", "Inno Setup 6")
    roots = [os.getenv(key) for key in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
    local = os.getenv("LOCALAPPDATA")
    if local:
        roots.append(Path(local) / "Programs")
    candidates = []
    for edition in editions:
        candidates.extend(Path(root) / edition / "ISCC.exe" for root in roots if root)
        if os.name == "nt":
            import winreg
            key_name = "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\" + edition + "_is1"
            for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
                    try:
                        with winreg.OpenKey(hive, key_name, 0, winreg.KEY_READ | view) as key:
                            directory, _ = winreg.QueryValueEx(key, "InstallLocation")
                        if isinstance(directory, str) and directory:
                            candidates.append(Path(os.path.expandvars(directory)) / "ISCC.exe")
                    except OSError:
                        continue
    candidates.append(shutil.which("ISCC.exe"))
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve(strict=True)
    raise FileNotFoundError("Inno Setup 7 or 6 compiler not found. Install it from https://jrsoftware.org/isdl.php or pass --iscc.")


def smoke_input(target):
    texts = ["가격이 저렴하고 핏이 딱 맞아요.", "색상이 사진과 다르고 착용감이 불편해요.",
             "기장이 길지만 신축성이 좋아요."]
    entries = []
    for page, ids in enumerate(((1, 2), (3,))):
        payload = {"meta": {"result": "SUCCESS"}, "data": {"total": 3, "page": {"page": page, "totalPages": 2},
                   "list": [{"no": i, "goods": {"goodsNo": 90000001}, "content": texts[i - 1]} for i in ids]}}
        body = json.dumps(payload, ensure_ascii=False)
        content = ({"text": body} if page == 0 else
                   {"encoding": "base64", "text": base64.b64encode(body.encode()).decode("ascii")})
        # The EXE reads the URLs as text only. The second host exercises the
        # Musinsa subdomain case without making network requests.
        host = "api.musinsa.com" if page == 0 else "capture-example.musinsa.com"
        url = f"https://{host}/api2/reviews/v1/list?goodsNo=90000001&page={page}"
        entries.append({"request": {"url": url}, "response": {"status": 200, "content": content}})
    target.write_text(json.dumps({"log": {"entries": entries}}, ensure_ascii=False), encoding="utf-8")


def write_stage(bundle, stage):
    stage.mkdir()
    shutil.copy2(bundle / EXE, stage / EXE)
    shutil.copytree(bundle / "_internal", stage / "_internal")
    for name in PATCHES:
        shutil.copyfile(ROOT / "payload" / Path(name).name, stage / "_internal" / name)
    shutil.copyfile(ROOT / "앱-사용안내.txt", stage / "사용안내.txt")


def smoke_check(exe, scratch, log):
    receipt, har, output = (scratch / name for name in ("check.log", "sample.har", "sample-report"))
    smoke_input(har)
    env = {k: v for k, v in os.environ.items() if k.upper() not in {
        "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "GEMINI_API_KEY", "GOOGLE_API_KEY",
    }}
    system = Path(os.environ["SystemRoot"])
    env["PATH"] = os.pathsep.join(map(str, (system / "System32", system)))
    try:
        subprocess.run([str(exe), "--bundle-check", str(receipt), str(har), str(output)],
                       cwd=scratch, env=env, stdin=subprocess.DEVNULL, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=900)
    finally:
        if receipt.is_file():
            print(receipt.read_text(encoding="utf-8", errors="replace"), file=log, flush=True)
    if not receipt.is_file() or "BUNDLE_CHECK_OK:" not in receipt.read_text(encoding="utf-8"):
        raise ValueError("The EXE did not confirm a complete analysis.")
    report_json = output / "delivery/report.json"
    report_html = output / "delivery/report.html"
    public = json.loads(report_json.read_bytes())
    status = json.loads((output / "analysis/status.json").read_bytes())
    imported = output / "analysis/inputs/imported-reviews.csv"
    config = json.loads((output / "analysis/config.json").read_bytes())
    if (public["har_coverage"] != {"total_reviews": 3, "total_pages": 2} or public["sample_pages"] != [0, 1]
            or "HAR 기준 전체 수집" not in report_html.read_text(encoding="utf-8") or status["status"] != "complete"
            or digest(report_json) != status["report_sha256"] or digest(report_html) != status["report_html_sha256"]
            or digest(imported) != config["source_csv_sha256"]):
        raise ValueError("The converted CSV or saved report did not match the completion record.")
    print("HAR -> CSV -> KoELECTRA -> HTML/JSON: passed (3 fictional reviews).", file=log, flush=True)


def build(bundle, compiler, log):
    print("[1/4] Checking the existing verified EXE...", flush=True)
    print(f"Installer compiler: {compiler}", file=log, flush=True)
    check_source(bundle)
    target_parent = ROOT / "dist-setup"
    target_parent.mkdir(exist_ok=True)
    destination = target_parent / "Setup.exe"
    if destination.exists():
        target_parent = target_parent / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        target_parent.mkdir()
        destination = target_parent / "Setup.exe"
    # Keep model asset paths short on Windows. Stage next to the validated bundle
    # on the developer's Desktop, while leaving that bundle untouched.
    desktop = Path.home() / "Desktop"
    stage_parent = desktop if desktop.is_dir() else bundle.parent
    payload_bytes = (bundle / EXE).stat().st_size + sum(
        path.stat().st_size for path in (bundle / "_internal").rglob("*") if path.is_file())
    same_drive = stage_parent.drive.lower() == target_parent.drive.lower()
    need_stage = 2 * payload_bytes + 256 * 1024 ** 2
    need_dest = payload_bytes + 64 * 1024 ** 2
    if (shutil.disk_usage(stage_parent).free < need_stage + (need_dest if same_drive else 0)
            or (not same_drive and shutil.disk_usage(target_parent).free < need_dest)):
        raise OSError(f"Not enough space to stage the app and installer. Free about {(need_stage + need_dest) / 1024**3:.1f} GiB.")
    with TemporaryDirectory(prefix="rh-", dir=stage_parent) as name:
        scratch = Path(name)
        staged = scratch / "app"
        print("[2/4] Copying the working EXE and adding HAR support...", flush=True)
        write_stage(bundle, staged)
        print("[3/4] Testing HAR import, analysis and report creation...", flush=True)
        smoke_check(staged / EXE, scratch, log)
        print("[4/4] Packaging the tested app and models into Setup.exe...", flush=True)
        script = scratch / "Setup.iss"
        shutil.copyfile(ROOT / script.name, script)
        subprocess.run([str(compiler), str(script)], cwd=scratch, stdin=subprocess.DEVNULL,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600)
        outputs = list((scratch / "out").iterdir())
        if len(outputs) != 1 or outputs[0].name != "Setup.exe":
            raise ValueError("The compiler did not produce a standalone Setup.exe.")
        produced = outputs[0]
        if produced.stat().st_size <= 1024:
            raise ValueError("The installer is unexpectedly small.")
        with produced.open("rb") as stream:
            if stream.read(2) != b"MZ":
                raise ValueError("The installer does not have a Windows executable header.")
        created = False
        try:
            with produced.open("rb") as source, destination.open("xb") as target:
                created = True
                shutil.copyfileobj(source, target, length=1024 * 1024)
            if digest(destination) != digest(produced):
                raise OSError("Setup.exe changed during copying.")
        except BaseException:
            if created:
                destination.unlink(missing_ok=True)
            raise
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path.home() / "Desktop/Review-EXE-Trace/dist-exe/Windows-Review-Tool")
    parser.add_argument("--iscc", type=Path, help="Path to ISCC.exe if installed in a custom folder")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Run this builder on the Windows PC holding the verified EXE.")
    log_path = ROOT / "setup-build.log"
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            try:
                result = build(args.bundle.resolve(), find_compiler(args.iscc), log)
            except Exception:
                traceback.print_exc(file=log)
                raise
    except Exception as error:
        print(f"BUILD FAILED: {error}\nBuild log: {log_path}", file=sys.stderr)
        return 1
    print(f"SETUP OK: {result}")
    try:
        os.startfile(str(result.parent))
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

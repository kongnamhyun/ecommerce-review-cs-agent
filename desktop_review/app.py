"""Windows review report launcher. Saved mode also works without a network."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from uuid import uuid4
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_delivery_report as delivery
from har_import import read_har

SAMPLE = ROOT / "desktop_review/saved/7323122/manifest.json"
LOCAL_CONFIG = ROOT / "desktop_review/local_config.json"


def saved_report(csv_path: Path, manifest: Path, output: Path) -> Path:
    # export() binds the full CSV to the validated report by SHA-256.
    delivery.export(csv_path, manifest, output)
    return report_path(output / "report.html")


def local_report(csv_path: Path, config: Path, output: Path, *, offline: bool,
                 diagnostic_log=None, allow_partial_har=False) -> Path:
    if csv_path.suffix.lower() == ".har":
        if not offline:
            raise ValueError("HAR는 KoELECTRA 오프라인 분석에서 사용할 수 있습니다.")
        capture = read_har(csv_path)
        if not capture.complete and not allow_partial_har:
            raise ValueError(f"HAR에 전체 {capture.total:,}건 중 {len(capture.rows):,}건만 있습니다 "
                             f"(페이지 {len(capture.pages):,}/{capture.total_pages:,}). "
                             "전체 HAR를 준비하거나 ‘일부 후기만 분석 허용’을 선택해 주세요.")
        with TemporaryDirectory(prefix="review-import-") as scratch:
            converted = Path(scratch) / "reviews.csv"
            capture.write_csv(converted)
            return analyze_csv(converted, config, output, offline=True, diagnostic_log=diagnostic_log,
                               har_totals=(capture.total, capture.total_pages))
    return analyze_csv(csv_path, config, output, offline=offline, diagnostic_log=diagnostic_log)


def analyze_csv(csv_path: Path, config: Path, output: Path, *, offline: bool,
                diagnostic_log=None, har_totals=None) -> Path:
    if not offline and not os.environ.get("GEMINI_API_KEY", "").strip():
        raise ValueError("이 PC의 실행 환경에 GEMINI_API_KEY를 설정해 주세요.")
    if not config.is_file():
        raise ValueError(f"로컬 분석 설정 파일을 찾을 수 없습니다. {config}")
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle), None)
    product_id = (row or {}).get("product_id") or ""
    if not re.fullmatch(r"[0-9]{1,40}", product_id):
        raise ValueError("CSV 첫 후기 행에 숫자로 된 상품 번호가 필요합니다.")

    blocked_env = {"REVIEW_BUNDLE_DIAGNOSTICS"}
    if offline:
        blocked_env.add("GEMINI_API_KEY")
    child_env = {key: value for key, value in os.environ.items() if key.upper() not in blocked_env}
    if diagnostic_log is not None and offline and product_id == "90000001":
        child_env["REVIEW_BUNDLE_DIAGNOSTICS"] = "1"
    arguments = [
        "--offline" if offline else "--live", "--local-config", str(config.resolve()), "--product-id", product_id,
        "--csv", str(csv_path.resolve()), "--output-dir", str(output.resolve()),
    ]
    if har_totals is not None:
        arguments.extend(["--har-totals", *map(str, har_totals)])
    exit_code, worker_error = run_worker(arguments, child_env)
    html = output / "delivery/report.html"
    if exit_code or not html.is_file() or not html.with_name("report.json").is_file():
        # The installer can retain worker details when it uses fictional input.
        # Normal GUI and CLI analyses never persist these diagnostics.
        if diagnostic_log is not None:
            print(f"Worker exit code: 0x{exit_code & 0xFFFFFFFF:08X}", file=diagnostic_log)
            print(worker_error[-16000:], file=diagnostic_log, flush=True)
        # Surface the runner's sanitized final error. Never display its stdout
        # or a traceback, which can contain private review/run information.
        errors = [line for line in worker_error.splitlines() if line.startswith("리포트 생성 실패. ")]
        message = errors[-1] if errors else "이 PC에서 분석을 완료하지 못했습니다."
        if exit_code and not errors:
            message += f" (실행 코드 0x{exit_code & 0xFFFFFFFF:08X})"
        if not offline and (key := os.environ.get("GEMINI_API_KEY")):
            message = message.replace(key, "[비공개]")
        raise ValueError(f"{message}\n실행 경로 {output}")
    return report_path(html)


def run_worker(arguments: list[str], env: dict[str, str]) -> tuple[int, str]:
    options = dict(cwd=ROOT, env=env, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if getattr(sys, "frozen", False):
        # Under PyInstaller sys.executable is this app, not a Python interpreter.
        with TemporaryDirectory(prefix="review-worker-") as scratch:
            log = Path(scratch) / "worker.log"
            result = subprocess.run(
                [sys.executable, "--review-worker", str(log), *arguments],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options,
            )
            return result.returncode, log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", str(ROOT / "scripts/run_product_report.py"), *arguments],
        capture_output=True, text=True, encoding="utf-8", errors="replace", **options,
    )
    return result.returncode, result.stderr


def report_path(html: Path) -> Path:
    # Microsoft Store Python may write under LocalCache even when the app uses
    # LOCALAPPDATA. Return the path that Explorer and the browser can see.
    return Path(os.path.realpath(html, strict=True))


def open_report(html: Path) -> bool:
    path = report_path(html)
    if os.name == "nt":
        os.startfile(str(path))
        return True
    return webbrowser.open(path.as_uri())


def run_gui(output_root: Path, config: Path) -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    window = tk.Tk()
    window.title("이커머스 후기 분석")
    window.minsize(640, 385)
    frame = ttk.Frame(window, padding=18)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(0, weight=1)

    csv_path = tk.StringVar()
    manifest = tk.StringVar(value=str(SAMPLE) if SAMPLE.is_file() else "")
    mode = tk.StringVar(value="offline")
    status = tk.StringVar(value="후기 CSV 또는 무신사 HAR를 선택해 주세요.")
    allow_partial = tk.BooleanVar(value=False)
    result_path = None
    results = Queue()

    def choose(variable, caption, kind, extension):
        selected = filedialog.askopenfilename(title=caption, filetypes=[(kind, extension), ("모든 파일", "*.*")])
        if selected:
            variable.set(selected)

    def open_current():
        if result_path is None:
            return
        try:
            if not open_report(result_path):
                raise OSError("no browser")
        except OSError:
            status.set(f"브라우저를 열지 못했습니다. {result_path}")

    def poll():
        nonlocal result_path
        try:
            path, message = results.get_nowait()
        except Empty:
            window.after(100, poll)
            return
        run_button.state(["!disabled"])
        if path is None:
            status.set(message)
            return
        result_path = path
        open_button.state(["!disabled"])
        status.set(f"{message}\n{result_path}")
        open_current()

    def start():
        nonlocal result_path
        if not csv_path.get():
            status.set("후기 CSV 또는 HAR를 먼저 선택해 주세요.")
            return
        source = Path(csv_path.get())
        mode_name = mode.get()
        manifest_name = manifest.get()
        is_har = source.suffix.lower() == ".har"
        allow_sample = allow_partial.get()
        if source.suffix.lower() not in {".csv", ".har"}:
            status.set("CSV 또는 HAR 파일을 선택해 주세요.")
            return
        if is_har and mode_name != "offline":
            status.set("HAR는 KoELECTRA 오프라인 분석에서 사용할 수 있습니다.")
            return
        if mode_name == "saved" and not manifest_name:
            status.set("저장 결과 매니페스트를 먼저 선택해 주세요.")
            return
        if mode_name == "live" and not messagebox.askokcancel(
            "이 PC에서 실제 분석", "전체 감성은 이 PC의 CPU에서 분석합니다.\n"
            "속성·근거 추출을 위해 비식별화한 후기 본문을 Gemini에 전송합니다.", parent=window,
        ):
            return
        result_path = None
        output = output_root / f"report-{uuid4().hex[:12]}"
        run_button.state(["disabled"])
        open_button.state(["disabled"])
        status.set({
            "saved": "저장 결과를 확인하고 있습니다.",
            "offline": "KoELECTRA로 전체 감성과 속성·근거를 분석 중입니다.",
            "live": "이 PC에서 분석 중입니다. Gemini 응답을 받는 동안 잠시 기다려 주세요.",
        }[mode_name])
        if is_har:
            status.set("HAR를 확인하고 CSV로 변환한 뒤 분석 중입니다.")

        def work():
            try:
                if mode_name == "saved":
                    path = saved_report(source, Path(manifest_name), output)
                    results.put((path, "저장 결과로 리포트를 만들었습니다."))
                else:
                    offline = mode_name == "offline"
                    path = local_report(source, config, output, offline=offline, allow_partial_har=allow_sample)
                    message = "KoELECTRA 오프라인 분석을 완료했습니다." if offline else "Gemini 분석을 완료했습니다."
                    if is_har:
                        message = "HAR 변환과 오프라인 분석을 완료했습니다."
                    results.put((path, message))
            except (OSError, ValueError, KeyError, TypeError) as error:
                results.put((None, str(error)))

        Thread(target=work, daemon=True).start()
        window.after(100, poll)

    ttk.Label(frame, text="후기 파일 (CSV / 무신사 HAR)").grid(row=0, column=0, sticky="w")
    ttk.Entry(frame, textvariable=csv_path, state="readonly").grid(row=1, column=0, sticky="ew")
    ttk.Button(frame, text="후기 파일 선택",
               command=lambda: choose(csv_path, "후기 CSV 또는 무신사 HAR 선택", "후기 파일", "*.csv *.har")).grid(row=1, column=1, padx=(8, 0))
    modes = ttk.Frame(frame)
    modes.grid(row=2, columnspan=2, sticky="w", pady=(14, 4))
    saved_options = ttk.Frame(frame)
    live_options = ttk.Frame(frame)
    offline_options = ttk.Frame(frame)
    for options in (saved_options, offline_options, live_options):
        options.columnconfigure(0, weight=1)
    ttk.Label(saved_options, text="저장 결과 매니페스트").grid(row=0, column=0, sticky="w")
    ttk.Entry(saved_options, textvariable=manifest, state="readonly").grid(row=1, column=0, sticky="ew")
    ttk.Button(saved_options, text="매니페스트 선택", command=lambda: choose(manifest, "매니페스트 선택", "JSON", "*.json")).grid(row=1, column=1, padx=(8, 0))
    ttk.Label(live_options, text="전체 감성은 이 PC의 CPU에서 분석합니다.\n"
              "속성·근거 추출에는 Gemini로 비식별화한 후기를 보냅니다.",
              wraplength=500).grid(row=0, column=0, sticky="w")

    ttk.Label(offline_options, text="전체 감성과 속성·근거를 이 PC에서 분석합니다. 인터넷과 API 키가 필요 없습니다.",
              wraplength=560).grid(row=0, column=0, sticky="w")
    ttk.Checkbutton(offline_options, text="HAR에 포함된 일부 후기만 분석 허용", variable=allow_partial).grid(row=1, column=0, sticky="w")
    options_by_mode = {"saved": saved_options, "offline": offline_options, "live": live_options}

    def show_mode():
        for options in options_by_mode.values():
            options.grid_remove()
        options_by_mode[mode.get()].grid(row=3, columnspan=2, sticky="ew")

    ttk.Radiobutton(modes, text="KoELECTRA 오프라인 분석", variable=mode, value="offline", command=show_mode).pack(side="left", padx=(0, 18))
    ttk.Radiobutton(modes, text="저장 결과 재현", variable=mode, value="saved", command=show_mode).pack(side="left", padx=(0, 18))
    ttk.Radiobutton(modes, text="Gemini 분석", variable=mode, value="live", command=show_mode).pack(side="left")
    show_mode()
    run_button = ttk.Button(frame, text="실행", command=start)
    run_button.grid(row=4, column=0, sticky="w", pady=(18, 8))
    open_button = ttk.Button(frame, text="HTML 리포트 열기", command=open_current, state="disabled")
    open_button.grid(row=4, column=1, sticky="e", pady=(18, 8))
    ttk.Label(frame, textvariable=status, wraplength=500).grid(row=5, columnspan=2, sticky="w")
    window.mainloop()


def main() -> int:
    if sys.version_info < (3, 10):
        print("Python 3.10 or newer is required.", file=sys.stderr)
        return 1
    env_dir = os.environ.get("LOCALAPPDATA")
    state = Path(env_dir) if env_dir else Path.home() / ".local/share"
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--csv", type=Path, help="CSV 입력으로 창 대신 명령줄에서 실행")
    inputs.add_argument("--har", type=Path, help="무신사 HAR 입력을 자동 변환하고 오프라인 분석")
    parser.add_argument("--allow-partial-har", action="store_true", help="누락된 후기가 있는 HAR 분석 허용")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="KoELECTRA와 Gemini 분석")
    modes.add_argument("--offline", action="store_true", help="KoELECTRA 오프라인 분석")
    parser.add_argument("--config", type=Path, default=LOCAL_CONFIG, help="KoELECTRA 체크포인트 설정 JSON")
    parser.add_argument("--manifest", type=Path, default=SAMPLE)
    parser.add_argument("--output-root", type=Path, default=state / "EcommerceReviewTool/reports")
    parser.add_argument("--open", action="store_true", help="명령행 모드에서 결과를 브라우저로 열기")
    args = parser.parse_args()
    if args.har is not None and (args.live or args.har.suffix.lower() != ".har"):
        parser.error("--har에는 .har 파일을 지정해 주세요. HAR는 오프라인 분석 전용입니다.")
    if args.allow_partial_har and args.har is None:
        parser.error("--allow-partial-har는 --har와 함께 지정해 주세요.")
    if args.csv is None and args.har is None:
        if args.live or args.offline:
            parser.error("--live 또는 --offline은 --csv와 함께 지정해 주세요.")
        run_gui(args.output_root, args.config)
        return 0
    try:
        output = args.output_root / f"report-{uuid4().hex[:12]}"
        if args.har is not None:
            html = local_report(args.har, args.config, output, offline=True,
                                allow_partial_har=args.allow_partial_har)
        else:
            html = (local_report(args.csv, args.config, output, offline=args.offline)
                if args.live or args.offline else saved_report(args.csv, args.manifest, output))
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1
    print(html)
    if args.open:
        try:
            if open_report(html):
                return 0
        except OSError:
            pass
        print("브라우저를 열지 못했습니다. 출력된 HTML 경로를 직접 열어 주세요.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

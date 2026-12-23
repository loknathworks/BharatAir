"""Desktop launcher for Bharat AI.

Works both from source (``python launcher.py``) and from the frozen Windows
executable built with PyInstaller (``BharatAI.exe``).

The launcher:
1. picks a free local port (starting at 8501),
2. starts the bundled Streamlit server with the same app in ``app.py``,
3. opens the app in the default browser once the server reports healthy,
4. keeps a console window open with the URL and stop instructions.

For the frozen build, files the user may want to edit live next to the
executable: ``.env`` (optional) and ``.streamlit\\secrets.toml`` (optional,
for the DeepSeek API key).
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

APP_TITLE = "Bharat AI"
DEFAULT_PORT = 8501
HOST = "127.0.0.1"


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _bundle_dir() -> Path:
    """Directory that contains the bundled application files (app.py, pages...)."""
    if _is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent


def _exe_dir() -> Path:
    """Directory where the executable lives (or the project root from source)."""
    if _is_frozen():
        return Path(sys.executable).resolve().parent
    return _bundle_dir()


def _configure_console() -> None:
    # Avoid cp1252 encoding errors when Streamlit or the app prints non-ASCII text.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleTitleW(  # type: ignore[attr-defined]
                f"{APP_TITLE} - keep this window open while using the app"
            )
        except Exception:  # noqa: BLE001
            pass


def _port_is_free(port: int, host: str = HOST) -> bool:
    """Return True only when nothing is listening on the port.

    Checks both loopback families (another app may listen on ``::`` only, as
    some Streamlit versions do on Windows) and tries binding on the loopback
    and wildcard addresses.
    """
    if not (1 <= port <= 65535):
        return False
    for family, address in ((socket.AF_INET, host), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.2)
                if probe.connect_ex((address, port)) == 0:
                    return False
        except OSError:
            pass
    for address in (host, "0.0.0.0"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind((address, port))
        except OSError:
            return False
    return True


def _choose_port(preferred: int, attempts: int = 25) -> int:
    upper = min(preferred + attempts, 65536)
    for port in range(max(preferred, 1), upper):
        if _port_is_free(port):
            return port
    raise RuntimeError(
        f"No free port found between {preferred} and {upper - 1}. "
        "Close some other Streamlit app or start again with a different --port."
    )


def _open_browser_when_ready(url: str, health_url: str, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as response:
                if response.status == 200:
                    try:
                        webbrowser.open(url)
                    except Exception:  # noqa: BLE001
                        pass
                    return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)
    print(f"[{APP_TITLE}] Server is taking longer than expected. Open {url} manually.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"{APP_TITLE} desktop launcher")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("BHARATAI_PORT") or os.getenv("AIRGUARD_PORT") or str(DEFAULT_PORT)),
        help=f"Preferred local port (default {DEFAULT_PORT}; next free port is used if busy).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start the server without opening the default browser.",
    )
    parser.add_argument(
        "--no-pause",
        action="store_true",
        help="Do not wait for Enter on a fatal error (used by automated checks).",
    )
    args = parser.parse_args(argv)

    _configure_console()
    frozen = _is_frozen()
    bundle_dir = _bundle_dir()
    exe_dir = _exe_dir()

    app_script = bundle_dir / "app.py"
    if not app_script.exists():
        raise FileNotFoundError(f"Application entry point not found: {app_script}")

    # Optional .env next to the executable (e.g. DEEPSEEK_API_KEY) for the frozen build.
    try:
        from dotenv import load_dotenv

        load_dotenv(exe_dir / ".env", override=False)
    except Exception:  # noqa: BLE001
        pass

    # When frozen, run from the executable folder so the editable .streamlit
    # folder next to the exe is picked up for theme config and secrets.
    if frozen:
        os.chdir(exe_dir)

    bundle_str = str(bundle_dir)
    if bundle_str not in sys.path:
        sys.path.insert(0, bundle_str)

    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    try:
        port = _choose_port(args.port)
    except RuntimeError as exc:
        print(f"[{APP_TITLE}] {exc}")
        return 1

    # Use the IPv4 loopback explicitly: "localhost" can resolve to ::1 first,
    # adding a connection timeout on machines where the server binds 127.0.0.1.
    url = f"http://{HOST}:{port}"
    health_url = f"http://{HOST}:{port}/_stcore/health"

    print("=" * 64)
    print(f"  {APP_TITLE} - Intelligent Air Quality Forecasting & Monitoring")
    print("=" * 64)
    print(f"  Starting at: {url}")
    print("  Keep this window OPEN while you use the app.")
    print("  Press Ctrl+C in this window to stop the app.")
    print("=" * 64)

    if not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(url, health_url),
            daemon=True,
        ).start()

    # Streamlit reads its command line from sys.argv.
    sys.argv = [
        "streamlit",
        "run",
        str(app_script),
        "--server.port",
        str(port),
        "--server.address",
        HOST,
        "--server.headless",
        "true",
        "--server.fileWatcherType",
        "none",
        "--browser.gatherUsageStats",
        "false",
        "--global.developmentMode",
        "false",
        "--client.toolbarMode",
        "minimal",
    ]

    from streamlit.web.cli import main as streamlit_main

    streamlit_main(prog_name="streamlit")
    return 0


def _run() -> int:
    try:
        return main()
    except KeyboardInterrupt:
        print(f"\n[{APP_TITLE}] Stopped.")
        return 0
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        details = traceback.format_exc()
        print(details)
        log_path = _exe_dir() / "BharatAI_error.log"
        try:
            log_path.write_text(details, encoding="utf-8")
        except Exception:  # noqa: BLE001
            log_path = None
        if log_path is not None:
            print(f"\n[{APP_TITLE}] Could not start. Details were written to:\n  {log_path}")
        if (
            _is_frozen()
            and "--no-pause" not in sys.argv
            and os.environ.get("BHARATAI_NO_PAUSE") != "1"
            and os.environ.get("AIRGUARD_NO_PAUSE") != "1"
        ):
            try:
                input("Press Enter to close this window...")
            except Exception:  # noqa: BLE001
                pass
        return 1


if __name__ == "__main__":
    raise SystemExit(_run())

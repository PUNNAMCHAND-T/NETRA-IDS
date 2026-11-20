#!/usr/bin/env python3
"""Capture automated high-resolution screenshots of NETRA-IDS dashboard views.

Serves the built frontend or connects to the live frontend dev server,
invokes headless Google Chrome / Microsoft Edge, and captures full-resolution
screenshots of each dashboard operational view for the report.

Saved to `artifacts/screenshots/` per docs/TASKS.md T7.4.
"""

from __future__ import annotations

import functools
import http.server
import json
import os
import shutil
import socket
import socketserver
import subprocess
import threading
import time
from pathlib import Path

from ids.utils.reproducibility import compute_file_sha256

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT_DIR / "frontend" / "dist"
SCREENSHOTS_DIR = ROOT_DIR / "artifacts" / "screenshots"
MANIFEST_PATH = ROOT_DIR / "artifacts" / "manifest.json"
BRAIN_DIR = Path(
    r"C:\Users\PUNNAM CHAND T\.gemini\antigravity\brain\3574a637-6b0e-4efb-b4da-ee39e1bf00ec"
)

STATIC_PORT = 4173


def find_browser() -> str:
    """Find installed Chrome or Edge executable on Windows/Linux."""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("msedge"),
        shutil.which("chromium"),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return str(c)
    raise FileNotFoundError("Could not find a headless-capable browser (Chrome or Edge).")


def is_port_open(host: str, port: int) -> bool:
    """Check if a network port is accepting TCP connections."""
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def run_server(server: socketserver.TCPServer) -> None:
    """Serve until shutdown."""
    server.serve_forever()


def capture_all() -> None:
    """Capture clean, non-duplicate screenshots of all 9 dark theme dashboard views."""
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove all existing screenshots to prevent any stale copies or duplicates
    for old_png in SCREENSHOTS_DIR.glob("*.png"):
        old_png.unlink(missing_ok=True)
    if BRAIN_DIR.exists():
        for old_png in BRAIN_DIR.glob("*.png"):
            old_png.unlink(missing_ok=True)

    browser_exe = find_browser()
    print(f"Using browser: {browser_exe}")

    server: socketserver.TCPServer | None = None
    if is_port_open("127.0.0.1", 3000):
        target_port = 3000
        print(f"Connecting to live Vite dev server on http://127.0.0.1:{target_port}")
    else:
        target_port = STATIC_PORT
        print(f"Serving dist: {DIST_DIR} on http://127.0.0.1:{target_port}")
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DIST_DIR))
        socketserver.TCPServer.allow_reuse_address = True
        server = socketserver.TCPServer(("127.0.0.1", STATIC_PORT), handler)
        t = threading.Thread(target=run_server, args=(server,), daemon=True)
        t.start()
        time.sleep(1.0)

    views = [
        ("dashboard_alerts.png", f"http://127.0.0.1:{target_port}/?tab=live&theme=dark"),
        (
            "dashboard_drawer.png",
            f"http://127.0.0.1:{target_port}/?tab=live&drawer=EX-001-DDOS&theme=dark",
        ),
        (
            "dashboard_alert_detail.png",
            f"http://127.0.0.1:{target_port}/?tab=attribution&theme=dark",
        ),
        ("dashboard_models.png", f"http://127.0.0.1:{target_port}/?tab=observatory&theme=dark"),
        (
            "dashboard_limits.png",
            f"http://127.0.0.1:{target_port}/?tab=limits&subtab=evasion&theme=dark",
        ),
        (
            "dashboard_limits_tab2_manipulation.png",
            f"http://127.0.0.1:{target_port}/?tab=limits&subtab=manipulation&theme=dark",
        ),
        (
            "dashboard_limits_tab3_poisoning.png",
            f"http://127.0.0.1:{target_port}/?tab=limits&subtab=poisoning&theme=dark",
        ),
        (
            "dashboard_limits_tab4_semantics.png",
            f"http://127.0.0.1:{target_port}/?tab=limits&subtab=semantics&theme=dark",
        ),
        ("dashboard_system.png", f"http://127.0.0.1:{target_port}/?tab=integrity&theme=dark"),
    ]

    try:
        for filename, url in views:
            out_file = SCREENSHOTS_DIR / filename
            print(f"Capturing {filename} from {url}...")
            cmd = [
                browser_exe,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--window-size=1440,960",
                "--virtual-time-budget=3000",
                f"--screenshot={out_file}",
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)  # noqa: S603
            if res.returncode != 0:
                print(f"Warning: browser returned code {res.returncode}: {res.stderr}")

            if out_file.exists():
                size_kb = out_file.stat().st_size / 1024
                print(f"  [SUCCESS] Saved {out_file.name} ({size_kb:.1f} KB)")
            else:
                print(f"  [FAIL] File was not created: {out_file}")

        # Copy captured screenshots to brain artifact directory if it exists
        if BRAIN_DIR.exists():
            for png in SCREENSHOTS_DIR.glob("*.png"):
                shutil.copy2(png, BRAIN_DIR / png.name)
            print(f"  [SUCCESS] Copied clean screenshots to brain artifact directory: {BRAIN_DIR}")

        # Synchronize manifest hashes (pruning all obsolete or duplicate screenshot entries)
        if MANIFEST_PATH.exists():
            with MANIFEST_PATH.open("r", encoding="utf-8") as f:
                manifest = json.load(f)

            # Strip all legacy screenshot entries (both forward and backward slashes)
            manifest = {
                k: v
                for k, v in manifest.items()
                if not (
                    k.startswith("artifacts/screenshots/")
                    or k.startswith("artifacts\\screenshots\\")
                )
            }

            for png in sorted(SCREENSHOTS_DIR.glob("*.png")):
                rel_posix = f"artifacts/screenshots/{png.name}"
                sha = compute_file_sha256(png)
                manifest[rel_posix] = sha

            with MANIFEST_PATH.open("w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
                f.write("\n")
            count = len(list(SCREENSHOTS_DIR.glob("*.png")))
            print(f"  [SUCCESS] Updated {count} clean screenshot hashes in manifest.json")

    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
            print("Static server shutdown complete.")


if __name__ == "__main__":
    capture_all()

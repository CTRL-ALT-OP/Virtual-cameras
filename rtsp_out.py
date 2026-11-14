"""Publish both camera pictures on a local RTSP server that OBS can open.

ffmpeg's built-in RTSP listener does not accept players reliably, and port 554 is
often blocked. One MediaMTX listens on 127.0.0.1:8554 (or the next free port).
ffmpeg pushes the wide shot to /1 and the PTZ picture to /2.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path


def find_tool(name: str) -> str | None:
    """Resolve a tool from PATH, then from a WinGet install that the shell has not reloaded."""
    found = shutil.which(name)
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        return None
    root = Path(local) / "Microsoft" / "WinGet" / "Packages"
    if not root.is_dir():
        return None
    matches = sorted(root.glob(f"**/{name}.exe"))
    return str(matches[-1]) if matches else None


def first_free_port(start: int, attempts: int = 30) -> int | None:
    for port in range(start, start + attempts):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            continue
        else:
            return port
        finally:
            sock.close()
    return None


def port_accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


class _Push:
    def __init__(self, path: str, label: str) -> None:
        self.path = path
        self.label = label
        self.url = ""
        self.latest: bytes | None = None
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.busy = False
        self.active = False
        self.announced = False
        self.ffmpeg: subprocess.Popen | None = None


class RtspOutput:
    def __init__(self, width: int, height: int, fps: int = 30, port: int = 8554) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.port = port
        self._pushes = (_Push("1", "wide"), _Push("2", "PTZ"))
        self._by_path = {push.path: push for push in self._pushes}
        self._running = False
        self._thread: threading.Thread | None = None
        self._push_threads: list[threading.Thread] = []
        self._mediamtx: subprocess.Popen | None = None

    def wants_frame(self, path: str) -> bool:
        push = self._by_path.get(path)
        return push is not None and push.active and not push.busy

    def submit(self, path: str, frame: bytes) -> None:
        push = self._by_path.get(path)
        if push is None:
            return
        with push.lock:
            push.latest = frame
            push.busy = True
            push.ready.set()

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._supervise, name="rtsp", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._running = False
        for push in self._pushes:
            push.active = False
            push.ready.set()
        self._stop(self._mediamtx)
        for push in self._pushes:
            self._stop(push.ffmpeg)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        for thread in self._push_threads:
            thread.join(timeout=2.0)

    def _supervise(self) -> None:
        ffmpeg = find_tool("ffmpeg")
        mediamtx = find_tool("mediamtx")
        if not ffmpeg or not mediamtx:
            missing = "ffmpeg" if not ffmpeg else "mediamtx"
            print(f"{missing} is not installed. The preview window is live; the OBS RTSP feeds are off.")
            print("Install both with: winget install Gyan.FFmpeg ; winget install bluenviron.mediamtx")
            return

        port = first_free_port(self.port)
        if port is None:
            print(f"No free TCP port from {self.port} upward. The OBS RTSP feeds are off.")
            return
        self.port = port
        for push in self._pushes:
            push.url = f"rtsp://127.0.0.1:{port}/{push.path}"

        for push in self._pushes:
            thread = threading.Thread(target=self._run_push, args=(ffmpeg, push), name=f"rtsp-{push.path}", daemon=True)
            thread.start()
            self._push_threads.append(thread)

        while self._running:
            if self._mediamtx is None or self._mediamtx.poll() is not None:
                self._mediamtx = self._spawn_mediamtx(mediamtx, port)
                if self._mediamtx is None or not self._wait_until(lambda: port_accepts(port), 4.0):
                    print(f"MediaMTX did not open 127.0.0.1:{port}.")
                    self._running = False
                    for push in self._pushes:
                        push.ready.set()
                    return
            time.sleep(0.4)

    def _run_push(self, ffmpeg: str, push: _Push) -> None:
        failures = 0
        while self._running:
            if not self._wait_until(lambda: port_accepts(self.port), 5.0):
                if not self._running:
                    return
                failures += 1
                if failures >= 3:
                    print(f"ffmpeg could not publish the {push.label} stream. The preview window is still live.")
                    return
                continue
            proc = self._spawn_ffmpeg(ffmpeg, push.url)
            if proc is None:
                return
            push.ffmpeg = proc
            push.active = True
            started = time.monotonic()
            self._pump(push, proc)
            push.active = False
            push.ffmpeg = None
            with push.lock:
                push.busy = False
            if not self._running:
                return
            if time.monotonic() - started < 2:
                failures += 1
                if failures >= 3:
                    print(f"ffmpeg could not publish the {push.label} stream. The preview window is still live.")
                    return
            else:
                failures = 0
            time.sleep(0.4)

    def _spawn_mediamtx(self, exe: str, port: int) -> subprocess.Popen | None:
        env = os.environ.copy()
        env["MTX_LOGLEVEL"] = "warn"
        env["MTX_RTSPADDRESS"] = f"127.0.0.1:{port}"
        try:
            proc = subprocess.Popen(
                [exe],
                cwd=str(Path(exe).parent),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            print(f"MediaMTX could not start: {exc}")
            return None
        threading.Thread(target=self._drain, args=(proc, "mediamtx"), daemon=True).start()
        return proc

    def _spawn_ffmpeg(self, exe: str, url: str) -> subprocess.Popen | None:
        cmd = [
            exe,
            "-loglevel",
            "warning",
            "-fflags",
            "nobuffer",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{self.width}x{self.height}",
            "-framerate",
            str(self.fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(self.fps),
            "-bf",
            "0",
            "-x264-params",
            "repeat-headers=1:scenecut=0",
            "-f",
            "rtsp",
            "-rtsp_transport",
            "tcp",
            url,
        ]
        try:
            return subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            print(f"ffmpeg could not start: {exc}")
            return None

    def _pump(self, push: _Push, proc: subprocess.Popen) -> None:
        assert proc.stdin is not None
        threading.Thread(target=self._drain, args=(proc, f"ffmpeg {push.path}"), daemon=True).start()
        while self._running and proc.poll() is None:
            if not push.ready.wait(timeout=0.3):
                continue
            with push.lock:
                frame = push.latest
                push.ready.clear()
            if not frame:
                push.busy = False
                continue
            try:
                proc.stdin.write(frame)
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                push.busy = False
                break
            if not push.announced and proc.poll() is None:
                push.announced = True
                print(f"OBS Media Source URL ({push.label}): {push.url}", flush=True)
            with push.lock:
                push.busy = False
        self._stop(proc)

    def _drain(self, proc: subprocess.Popen, label: str) -> None:
        if proc.stderr is None:
            return
        for raw in proc.stderr:
            line = raw.decode("utf-8", "replace").strip()
            if line:
                print(f"{label}: {line}", flush=True)

    def _wait_until(self, ready, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self._running:
            if ready():
                return True
            time.sleep(0.1)
        return False

    def _stop(self, proc: subprocess.Popen | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        proc.kill()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass

"""Windows OS shutdown countdown controller with Safe/Test mode guard."""
from __future__ import annotations

import os
import platform
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class ShutdownStatus:
    """Snapshot of the shutdown controller state."""

    platform: str
    os_supported: bool
    safe_mode: bool
    pending: bool
    countdown_seconds: int
    remaining_seconds: int
    reason: Optional[str] = None
    last_action: Optional[str] = None
    triggered_at: Optional[float] = None


class ShutdownController:
    """Manages delayed OS shutdown (15s countdown) with Safe Mode and abort support."""

    def __init__(
        self,
        countdown_seconds: int = 15,
        safe_mode: Optional[bool] = None,
        runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    ) -> None:
        self.countdown_seconds = countdown_seconds
        if safe_mode is None:
            env_val = os.getenv("SAFE_MODE", "true").strip().lower()
            self.safe_mode = env_val not in {"0", "false", "no", "off"}
        else:
            self.safe_mode = safe_mode
        self._runner = runner or subprocess.run
        self._lock = threading.Lock()
        self._pending = False
        self._triggered_at: Optional[float] = None
        self._reason: Optional[str] = None
        self._last_action: Optional[str] = None
        self._timer: Optional[threading.Timer] = None

    @property
    def os_supported(self) -> bool:
        return platform.system().lower() == "windows"

    def set_safe_mode(self, enabled: bool) -> ShutdownStatus:
        with self._lock:
            self.safe_mode = bool(enabled)
            self._last_action = f"Safe mode {'enabled' if self.safe_mode else 'disabled (real OS shutdown armed)'}"
        return self.status()

    def trigger(self, reason: str = "Suspicious behavioral biometric activity detected") -> ShutdownStatus:
        """Start the 15-second shutdown countdown (executes Windows shutdown only when armed)."""
        with self._lock:
            if self._pending:
                return self._snapshot_locked()
            self._pending = True
            self._triggered_at = time.time()
            self._reason = reason

            if self.safe_mode or not self.os_supported:
                mode_note = "Safe/Test mode" if self.safe_mode else f"Non-Windows host ({platform.system()})"
                self._last_action = f"Simulated {self.countdown_seconds}s shutdown countdown ({mode_note}): {reason}"
                self._timer = threading.Timer(self.countdown_seconds, self._finish_simulated)
                self._timer.daemon = True
                self._timer.start()
            else:
                # Arm Windows native shutdown with countdown so `shutdown /a` can cancel it if aborted.
                cmd = [
                    "shutdown",
                    "/s",
                    "/t",
                    str(self.countdown_seconds),
                    "/c",
                    f"Biometric Guard: {reason[:120]}",
                ]
                self._runner(cmd, check=False, capture_output=True, text=True)
                self._last_action = f"Windows shutdown scheduled in {self.countdown_seconds}s: {reason}"
                self._timer = threading.Timer(self.countdown_seconds, self._finish_real)
                self._timer.daemon = True
                self._timer.start()

            return self._snapshot_locked()

    def abort(self) -> ShutdownStatus:
        """Cancel an active shutdown countdown."""
        with self._lock:
            was_pending = self._pending
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._pending = False
            self._triggered_at = None
            if was_pending and not self.safe_mode and self.os_supported:
                self._runner(["shutdown", "/a"], check=False, capture_output=True, text=True)
                self._last_action = "Windows shutdown aborted (shutdown /a)"
            elif was_pending:
                self._last_action = "Simulated shutdown countdown aborted"
            else:
                self._last_action = "No active shutdown countdown to abort"
            self._reason = None
            return self._snapshot_locked()

    def _finish_simulated(self) -> None:
        with self._lock:
            if self._pending:
                self._pending = False
                self._last_action = f"Simulated shutdown completed after {self.countdown_seconds}s"

    def _finish_real(self) -> None:
        with self._lock:
            if self._pending:
                self._pending = False
                self._last_action = "Windows shutdown command elapsed"

    def _snapshot_locked(self) -> ShutdownStatus:
        remaining = 0
        if self._pending and self._triggered_at is not None:
            elapsed = int(time.time() - self._triggered_at)
            remaining = max(0, self.countdown_seconds - elapsed)
        return ShutdownStatus(
            platform=platform.system(),
            os_supported=self.os_supported,
            safe_mode=self.safe_mode,
            pending=self._pending,
            countdown_seconds=self.countdown_seconds,
            remaining_seconds=remaining,
            reason=self._reason,
            last_action=self._last_action,
            triggered_at=self._triggered_at,
        )

    def status(self) -> ShutdownStatus:
        with self._lock:
            return self._snapshot_locked()

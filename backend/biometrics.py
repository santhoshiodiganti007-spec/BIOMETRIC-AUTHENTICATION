"""Biometric feature extraction, verification, and profile store built on model.py & data.py."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data import KEY_NAMES, MOUSE_NAMES, features
from model import AuthModel, ContinuousPolicy

# Default signed-log scaling baselines used when no trained manifest checkpoint is loaded.
DEFAULT_KEY_MEAN = np.array([0.11, 0.22, 0.12, 0.22], dtype=np.float32)
DEFAULT_KEY_STD = np.array([0.08, 0.18, 0.18, 0.18], dtype=np.float32)
DEFAULT_MOUSE_MEAN = np.array([0.025, 0.0, 0.0, 4.8, 0.0, 0.0, 0.0, 0.05], dtype=np.float32)
DEFAULT_MOUSE_STD = np.array([0.04, 2.2, 2.2, 2.0, 4.5, 0.7, 0.7, 0.22], dtype=np.float32)

# Indices in signed-log space where magnitude rather than signed direction characterizes user rhythm.
KEY_TOLERANCE_FLOOR = np.array([0.05, 0.16, 0.16, 0.16], dtype=np.float32)
MOUSE_TOLERANCE_FLOOR = np.array([0.04, 1.1, 1.1, 1.8, 3.5, 0.6, 0.6, 0.35], dtype=np.float32)

BASELINE_LOGIN_THRESHOLD = 0.56
BASELINE_MONITOR_THRESHOLD = 0.52


def events_to_dataframe(events: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert frontend capture events into the schema expected by data.features()."""
    rows = []
    for ev in events:
        etype = str(ev.get("event", "")).strip()
        if etype not in {"keydown", "keyup", "mousemove", "mousedown", "mouseup"}:
            continue
        t = float(ev.get("time", 0.0))
        key_id = ev.get("key_id", ev.get("key", 0))
        xpos = ev.get("x", ev.get("xpos", np.nan))
        ypos = ev.get("y", ev.get("ypos", np.nan))
        rows.append(
            {
                "time": t,
                "event": etype,
                "key": int(key_id) if key_id is not None else 0,
                "xpos": float(xpos) if xpos is not None else np.nan,
                "ypos": float(ypos) if ypos is not None else np.nan,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["time", "event", "key", "xpos", "ypos"])
    frame = pd.DataFrame(rows).sort_values("time", kind="stable")
    return frame


def _signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _hash_secret(secret: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt, 100_000)
    return salt.hex(), digest.hex()


class BiometricEngine:
    """Loads AuthModel (trained checkpoint or baseline), manages user profiles, and scores logins."""

    def __init__(
        self,
        profiles_path: Optional[Path] = None,
        model_path: Optional[Path] = None,
    ) -> None:
        root = Path(__file__).resolve().parent.parent
        self.profiles_path = Path(profiles_path or os.getenv("PROFILES_PATH", root / "profiles.json"))
        self.model_path = Path(model_path or os.getenv("MODEL_PATH", root / "runs" / "gated_42" / "best.pt"))
        self._lock = threading.Lock()
        self._sessions: Dict[str, ContinuousPolicy] = {}

        self.trained = False
        self.threshold = BASELINE_LOGIN_THRESHOLD
        self.scaling = {
            "key": {"mean": DEFAULT_KEY_MEAN.tolist(), "std": DEFAULT_KEY_STD.tolist()},
            "mouse": {"mean": DEFAULT_MOUSE_MEAN.tolist(), "std": DEFAULT_MOUSE_STD.tolist()},
        }

        torch.manual_seed(42)
        self.model = AuthModel(4, 8, mode="gated")
        if self.model_path.exists():
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            self.model = AuthModel(4, 8, mode=ckpt.get("mode", "gated"))
            self.model.load_state_dict(ckpt["model"])
            self.threshold = float(ckpt.get("threshold", BASELINE_LOGIN_THRESHOLD))
            manifest = ckpt.get("manifest", {})
            if "scaling" in manifest:
                self.scaling = manifest["scaling"]
            self.trained = True
        self.model.eval()

    def _scale_features(
        self, k: np.ndarray, m: np.ndarray, km: np.ndarray, mm: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        out = {}
        for mod, raw, mask in [("key", k, km), ("mouse", m, mm)]:
            slog = _signed_log(raw)
            mean = np.asarray(self.scaling[mod]["mean"], dtype=np.float32)
            std = np.asarray(self.scaling[mod]["std"], dtype=np.float32).clip(0.001)
            scaled = np.where(mask[..., None], ((slog - mean) / std).clip(-8.0, 8.0), 0.0).astype(np.float32)
            out[mod] = scaled
        return out["key"], out["mouse"]

    def _extract(self, events: List[Dict[str, Any]]) -> Dict[str, Any]:
        frame = events_to_dataframe(events)
        k, m, km, mm = features(frame)
        key_count = int(km.sum())
        mouse_count = int(mm.sum())
        k_scaled, m_scaled = self._scale_features(k, m, km, mm)

        # Compute summary stats on signed-log features (using abs deltas/accel for rotation-invariant rhythm).
        k_slog = _signed_log(k)
        m_slog = _signed_log(m)
        m_mag = m_slog.copy()
        m_mag[:, 1:3] = np.abs(m_mag[:, 1:3])
        m_mag[:, 4] = np.abs(m_mag[:, 4])

        stats: Dict[str, Any] = {}
        if key_count >= 4:
            kv = k_slog[km]
            # Use median for rhythm robustness against occasional thinking pauses.
            stats["key_mean"] = np.median(kv, axis=0).tolist()
            stats["key_std"] = kv.std(0).tolist()
        if mouse_count >= 4:
            mv = m_mag[mm]
            stats["mouse_mean"] = np.median(mv, axis=0).tolist()
            stats["mouse_std"] = mv.std(0).tolist()

        return {
            "k_scaled": k_scaled,
            "m_scaled": m_scaled,
            "km": km,
            "mm": mm,
            "key_count": key_count,
            "mouse_count": mouse_count,
            "stats": stats,
        }

    def _embed(self, ext: Dict[str, Any]) -> np.ndarray:
        with torch.no_grad():
            emb = self.model(
                torch.from_numpy(ext["k_scaled"]).unsqueeze(0),
                torch.from_numpy(ext["m_scaled"]).unsqueeze(0),
                torch.from_numpy(ext["km"]).unsqueeze(0),
                torch.from_numpy(ext["mm"]).unsqueeze(0),
            )[0]
        return emb.cpu().numpy()

    def _load_profiles(self) -> Dict[str, Any]:
        if not self.profiles_path.exists():
            return {}
        try:
            return json.loads(self.profiles_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _save_profiles(self, data: Dict[str, Any]) -> None:
        self.profiles_path.parent.mkdir(parents=True, exist_ok=True)
        self.profiles_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def list_users(self) -> List[Dict[str, Any]]:
        with self._lock:
            profiles = self._load_profiles()
        return [
            {
                "username": u,
                "enrolled_at": p.get("enrolled_at"),
                "key_events": p.get("key_events", 0),
                "mouse_events": p.get("mouse_events", 0),
                "has_passphrase": bool(p.get("secret_hash")),
            }
            for u, p in sorted(profiles.items())
        ]

    def enroll(self, username: str, events: List[Dict[str, Any]], passphrase: Optional[str] = None) -> Dict[str, Any]:
        clean_user = username.strip()
        if not clean_user:
            raise ValueError("Username is required.")
        ext = self._extract(events)
        if ext["key_count"] < 5 or ext["mouse_count"] < 5:
            raise ValueError(
                f"Need at least 5 completed keystrokes and 5 mouse movements to enroll "
                f"(received {ext['key_count']} keys, {ext['mouse_count']} mouse events)."
            )

        emb = self._embed(ext)
        profile: Dict[str, Any] = {
            "username": clean_user,
            "enrolled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "embedding": emb.tolist(),
            "stats": ext["stats"],
            "key_events": ext["key_count"],
            "mouse_events": ext["mouse_count"],
        }
        if passphrase:
            salt_hex, digest_hex = _hash_secret(passphrase)
            profile["secret_salt"] = salt_hex
            profile["secret_hash"] = digest_hex

        with self._lock:
            profiles = self._load_profiles()
            profiles[clean_user] = profile
            self._save_profiles(profiles)

        return {
            "username": clean_user,
            "enrolled_at": profile["enrolled_at"],
            "key_events": ext["key_count"],
            "mouse_events": ext["mouse_count"],
            "model_mode": "trained" if self.trained else "baseline",
        }

    def _score(self, profile: Dict[str, Any], ext: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        probe_emb = self._embed(ext)
        enroll_emb = np.asarray(profile["embedding"], dtype=np.float32)
        emb_cosine = float(np.dot(probe_emb, enroll_emb))

        feature_contributions: Dict[str, float] = {}
        if self.trained:
            # Trained model uses direct cosine similarity + AuthModel feature occlusion.
            with torch.no_grad():
                kt = torch.from_numpy(ext["k_scaled"]).unsqueeze(0)
                mt = torch.from_numpy(ext["m_scaled"]).unsqueeze(0)
                kmt = torch.from_numpy(ext["km"]).unsqueeze(0)
                mmt = torch.from_numpy(ext["mm"]).unsqueeze(0)
                et = torch.from_numpy(enroll_emb)
                for mod, names, tensor in [("key", KEY_NAMES, kt), ("mouse", MOUSE_NAMES, mt)]:
                    for idx, name in enumerate(names):
                        alt = tensor.clone()
                        alt[:, :, idx] = 0.0
                        if mod == "key":
                            changed = float((self.model(alt, mt, kmt, mmt)[0] * et).sum())
                        else:
                            changed = float((self.model(kt, alt, kmt, mmt)[0] * et).sum())
                        feature_contributions[f"{mod}/{name}"] = round(emb_cosine - changed, 4)
            return float(emb_cosine), feature_contributions

        # Baseline mode: prioritize stable keystroke rhythm and robust mouse dynamics over untrained Transformer weights.
        weighted_scores: List[Tuple[float, float]] = []
        stats = profile.get("stats", {})
        probe_stats = ext["stats"]

        if "key_mean" in stats and "key_mean" in probe_stats:
            em = np.asarray(stats["key_mean"], dtype=np.float32)
            es = np.asarray(stats["key_std"], dtype=np.float32)
            pm = np.asarray(probe_stats["key_mean"], dtype=np.float32)
            tol = np.maximum(es * 1.8, KEY_TOLERANCE_FLOOR)
            dz = np.abs(pm - em) / tol
            # Weight keystroke hold/intervals higher (2.0 each) as the primary behavioral anchor.
            for name, d_val in zip(KEY_NAMES, dz):
                sim_f = float(np.exp(-0.35 * d_val))
                feature_contributions[f"key/{name}"] = round(sim_f, 4)
                weighted_scores.append((sim_f, 2.0))

        if "mouse_mean" in stats and "mouse_mean" in probe_stats:
            em = np.asarray(stats["mouse_mean"], dtype=np.float32)
            es = np.asarray(stats["mouse_std"], dtype=np.float32)
            pm = np.asarray(probe_stats["mouse_mean"], dtype=np.float32)
            tol = np.maximum(es * 2.0, MOUSE_TOLERANCE_FLOOR)
            # Focus on interval, displacement magnitude, speed, and button indicator (skip noisy 2nd-derivative accel).
            active_idx = [0, 1, 2, 3, 7]
            dz = np.abs(pm[active_idx] - em[active_idx]) / tol[active_idx]
            for idx, d_val in zip(active_idx, dz):
                sim_f = float(np.exp(-0.35 * d_val))
                feature_contributions[f"mouse/{MOUSE_NAMES[idx]}"] = round(sim_f, 4)
                weighted_scores.append((sim_f, 1.0))

        if weighted_scores:
            total_w = sum(w for _, w in weighted_scores)
            stat_sim = sum(s * w for s, w in weighted_scores) / total_w
        else:
            stat_sim = 0.0
        emb_01 = float(np.clip((emb_cosine + 1.0) / 2.0, 0.0, 1.0))
        combined = 0.10 * emb_01 + 0.90 * stat_sim
        return round(combined, 4), feature_contributions

    def verify_login(
        self, username: str, events: List[Dict[str, Any]], passphrase: Optional[str] = None
    ) -> Dict[str, Any]:
        clean_user = username.strip()
        with self._lock:
            profiles = self._load_profiles()
            profile = profiles.get(clean_user)

        if profile is None:
            raise KeyError(f"User '{clean_user}' is not enrolled yet.")

        if profile.get("secret_hash"):
            if not passphrase:
                return {
                    "status": "suspicious",
                    "authorized": False,
                    "similarity": 0.0,
                    "threshold": self.threshold,
                    "reason": "Missing required passphrase for enrolled account",
                    "feature_scores": {},
                    "key_events": 0,
                    "mouse_events": 0,
                }
            _, candidate = _hash_secret(passphrase, profile["secret_salt"])
            if candidate != profile["secret_hash"]:
                return {
                    "status": "suspicious",
                    "authorized": False,
                    "similarity": 0.0,
                    "threshold": self.threshold,
                    "reason": "Passphrase mismatch during login",
                    "feature_scores": {},
                    "key_events": 0,
                    "mouse_events": 0,
                }

        ext = self._extract(events)
        if ext["key_count"] < 4 and ext["mouse_count"] < 4:
            return {
                "status": "insufficient_evidence",
                "authorized": False,
                "similarity": None,
                "threshold": self.threshold,
                "reason": "Provide at least 4 keystrokes or 4 mouse movements to verify identity.",
                "feature_scores": {},
                "key_events": ext["key_count"],
                "mouse_events": ext["mouse_count"],
            }

        similarity, feature_scores = self._score(profile, ext)
        authorized = similarity >= self.threshold
        session_token = None
        if authorized:
            session_token = hashlib.sha256(f"{clean_user}:{time.time()}:{os.urandom(8).hex()}".encode()).hexdigest()[:24]
            mon_threshold = self.threshold if self.trained else BASELINE_MONITOR_THRESHOLD
            with self._lock:
                self._sessions[session_token] = ContinuousPolicy(threshold=mon_threshold, failures=2)

        return {
            "status": "authorized" if authorized else "suspicious",
            "authorized": authorized,
            "similarity": round(float(similarity), 4),
            "threshold": round(float(self.threshold), 4),
            "reason": (
                "Behavioral profile verified. You can use the system happily."
                if authorized
                else f"Suspicious behavioral anomaly (similarity {similarity:.3f} < threshold {self.threshold:.3f})."
            ),
            "feature_scores": feature_scores,
            "key_events": ext["key_count"],
            "mouse_events": ext["mouse_count"],
            "session_token": session_token,
            "model_mode": "trained" if self.trained else "baseline",
        }

    def monitor_session(self, username: str, session_token: str, events: List[Dict[str, Any]]) -> Dict[str, Any]:
        with self._lock:
            profiles = self._load_profiles()
            profile = profiles.get(username.strip())
            policy = self._sessions.get(session_token)

        if profile is None or policy is None:
            raise KeyError("Active session not found.")

        ext = self._extract(events)
        if ext["key_count"] < 4 and ext["mouse_count"] < 4:
            decision = policy.update(None)
            return {
                "decision": decision,
                "similarity": None,
                "threshold": policy.threshold,
                "consecutive_failures": policy.bad,
                "failures_required": policy.required,
                "key_events": ext["key_count"],
                "mouse_events": ext["mouse_count"],
            }

        similarity, feature_scores = self._score(profile, ext)
        decision = policy.update(similarity)
        return {
            "decision": decision,
            "similarity": round(float(similarity), 4),
            "threshold": round(float(policy.threshold), 4),
            "consecutive_failures": policy.bad,
            "failures_required": policy.required,
            "feature_scores": feature_scores,
            "key_events": ext["key_count"],
            "mouse_events": ext["mouse_count"],
        }

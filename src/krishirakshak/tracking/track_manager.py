"""Per-track memory on top of the segmenter's ByteTrack IDs.

Keeps: how many frames a plant was seen, fused classifier probabilities (EMA),
the decision already taken (so SPRAY_ON / NO_SPRAY is emitted ONCE per plant),
and the robot-frame "world" positions already sprayed (so a plant that loses its
track ID and gets a new one is still not sprayed twice).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrackState:
    track_id: int
    first_seen: float
    last_seen: float
    hits: int = 0
    probs: np.ndarray | None = None
    role_votes: dict = field(default_factory=dict)
    decision: str | None = None        # SPRAY_ON | NO_SPRAY | None (undecided)
    reason: str = ""
    sprayed: bool = False
    event: dict | None = None
    spray_at: float = 0.0              # simulated valve opens at this time (after the spray delay)
    spray_until: float = 0.0           # ... and closes at this time

    def update_probs(self, p: np.ndarray, alpha: float):
        self.probs = p.copy() if self.probs is None else (1 - alpha) * self.probs + alpha * p

    @property
    def role(self) -> str:
        return max(self.role_votes, key=self.role_votes.get) if self.role_votes else "unknown"


class TrackManager:
    def __init__(self, smoothing: float = 0.6, max_age_s: float = 3.0, duplicate_radius_cm: float = 5.0):
        self.alpha = float(smoothing)
        self.max_age_s = max_age_s
        self.dup_r = float(duplicate_radius_cm)
        self.tracks: dict[int, TrackState] = {}
        self.sprayed_world: list[np.ndarray] = []     # robot-odometry world XY (cm)
        self._next_local_id = -1                      # negative ids for untracked detections

    def get(self, track_id: int | None, now: float) -> TrackState:
        if track_id is None:                          # untracked: transient state, never persisted
            self._next_local_id -= 1
            return TrackState(self._next_local_id, now, now)
        st = self.tracks.get(track_id)
        if st is None:
            st = self.tracks[track_id] = TrackState(track_id, now, now)
        return st

    def observe(self, st: TrackState, now: float, role: str, probs: np.ndarray | None):
        st.hits += 1
        st.last_seen = now
        st.role_votes[role] = st.role_votes.get(role, 0) + 1
        if probs is not None:
            st.update_probs(probs, self.alpha)

    def near_sprayed(self, world_xy) -> bool:
        if world_xy is None or not self.sprayed_world:
            return False
        d = np.linalg.norm(np.asarray(self.sprayed_world) - np.asarray(world_xy)[None], axis=1)
        return bool((d <= self.dup_r).any())

    def mark_sprayed(self, st: TrackState, world_xy):
        st.sprayed = True
        if world_xy is not None:
            self.sprayed_world.append(np.asarray(world_xy, dtype=float))

    def prune(self, now: float):
        for tid in [t for t, s in self.tracks.items() if now - s.last_seen > self.max_age_s]:
            del self.tracks[tid]
        if len(self.sprayed_world) > 5000:
            self.sprayed_world = self.sprayed_world[-5000:]

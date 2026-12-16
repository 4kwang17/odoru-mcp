"""Dense per-frame bone motion container + conversion to/from VMD."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import quat
from .vmd import BoneKey, Motion, bone_interp, reduce_keys, sample_bone_tracks


@dataclass
class BoneMotion:
    n: int
    fps: float = 30.0
    rot: dict[str, np.ndarray] = field(default_factory=dict)  # bone -> (n,4) local rotation
    pos: dict[str, np.ndarray] = field(default_factory=dict)  # bone -> (n,3) local translation

    def get_rot(self, name: str) -> np.ndarray:
        r = self.rot.get(name)
        return r if r is not None else np.tile(quat.IDENTITY, (self.n, 1))

    def get_pos(self, name: str) -> np.ndarray:
        p = self.pos.get(name)
        return p if p is not None else np.zeros((self.n, 3))

    def to_vmd(self, model_name: str = "", rot_tol_deg: float = 0.35, pos_tol: float = 0.015) -> Motion:
        m = Motion(model_name=model_name)
        interp = bone_interp()
        tol = np.radians(rot_tol_deg)
        for name in sorted(set(self.rot) | set(self.pos)):
            r = quat.continuous(quat.normalize(self.get_rot(name)))
            p = self.get_pos(name)
            keep = set(reduce_keys(r, tol, is_quat=True))
            if name in self.pos:
                keep |= set(reduce_keys(p, pos_tol))
            for i in sorted(keep):
                frame = int(round(i * 30.0 / self.fps))
                m.bones.append(BoneKey(name, frame, tuple(p[i]), tuple(r[i]), interp))
        return m

    @classmethod
    def from_vmd(cls, motion: Motion, n: int | None = None) -> "BoneMotion":
        n = n or (max((k.frame for k in motion.bones), default=0) + 1)
        bm = cls(n=n)
        for name, (P, R) in sample_bone_tracks(motion, n).items():
            bm.rot[name] = R
            if np.abs(P).max() > 1e-9:
                bm.pos[name] = P
        return bm

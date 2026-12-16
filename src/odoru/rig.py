"""MMD rig description built from a PMX: standard bone lookup + vectorised FK."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import quat
from .pmx import BONE_INHERIT_ROT, BONE_INHERIT_TRANS, BONE_TAIL_IS_BONE, PmxModel

# role -> accepted bone names (first match wins)
ROLE_NAMES: dict[str, list[str]] = {
    "root": ["全ての親"],
    "center": ["センター"],
    "groove": ["グルーブ"],
    "waist": ["腰"],
    "lower": ["下半身"],
    "upper": ["上半身"],
    "upper2": ["上半身2", "上半身２"],
    "neck": ["首"],
    "head": ["頭"],
}
for _side, _jp in (("L", "左"), ("R", "右")):
    ROLE_NAMES.update(
        {
            f"shoulder_{_side}": [f"{_jp}肩"],
            f"arm_{_side}": [f"{_jp}腕"],
            f"elbow_{_side}": [f"{_jp}ひじ", f"{_jp}肘"],
            f"wrist_{_side}": [f"{_jp}手首"],
            f"middle1_{_side}": [f"{_jp}中指１", f"{_jp}中指1"],
            f"leg_{_side}": [f"{_jp}足"],
            f"knee_{_side}": [f"{_jp}ひざ", f"{_jp}膝"],
            f"ankle_{_side}": [f"{_jp}足首"],
            f"toe_{_side}": [f"{_jp}つま先"],
            f"legik_{_side}": [f"{_jp}足ＩＫ", f"{_jp}足IK"],
            f"toeik_{_side}": [f"{_jp}つま先ＩＫ", f"{_jp}つま先IK"],
        }
    )

REQUIRED_ROLES = ["center", "lower", "upper", "neck", "head"] + [
    f"{r}_{s}" for s in "LR" for r in ("arm", "elbow", "wrist", "leg", "knee", "ankle")
]
OPTIONAL_ROLES = ["root", "groove", "waist", "upper2"] + [
    f"{r}_{s}" for s in "LR" for r in ("shoulder", "toe", "legik", "toeik")
]


@dataclass
class Rig:
    names: list[str]
    parents: np.ndarray
    rest: np.ndarray  # (B,3) MMD units
    tails: np.ndarray  # (B,3) world tail positions (or head if none)
    inherit: list[tuple[int, float, bool, bool]]  # (parent, weight, rot, trans)
    roles: dict[str, int] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)

    @classmethod
    def from_pmx(cls, model: PmxModel) -> "Rig":
        names = [b.name for b in model.bones]
        parents = np.array([b.parent for b in model.bones], dtype=int)
        rest = np.array([b.position for b in model.bones], dtype=np.float64)
        tails = rest.copy()
        inherit = []
        for i, b in enumerate(model.bones):
            if b.flags & BONE_TAIL_IS_BONE:
                if 0 <= b.tail_bone < len(rest):
                    tails[i] = rest[b.tail_bone]
            else:
                tails[i] = rest[i] + np.array(b.tail_offset)
            inherit.append(
                (b.inherit_parent, b.inherit_weight, bool(b.flags & BONE_INHERIT_ROT), bool(b.flags & BONE_INHERIT_TRANS))
            )
        rig = cls(names=names, parents=parents, rest=rest, tails=tails, inherit=inherit)
        index = {}
        for i, n in enumerate(names):
            index.setdefault(n, i)
        for role, cands in ROLE_NAMES.items():
            for c in cands:
                if c in index:
                    rig.roles[role] = index[c]
                    break
        rig.order = rig._topo_order()
        return rig

    def _topo_order(self) -> list[int]:
        n = len(self.names)
        done = [False] * n
        order: list[int] = []
        visiting = set()

        def visit(i: int):
            if done[i] or i in visiting:
                return
            visiting.add(i)
            p = self.parents[i]
            if 0 <= p < n:
                visit(p)
            ip = self.inherit[i][0]
            if (self.inherit[i][2] or self.inherit[i][3]) and 0 <= ip < n:
                visit(ip)
            visiting.discard(i)
            done[i] = True
            order.append(i)

        for i in range(n):
            visit(i)
        return order

    def idx(self, role: str) -> int | None:
        return self.roles.get(role)

    def name(self, role: str) -> str | None:
        i = self.roles.get(role)
        return None if i is None else self.names[i]

    def missing_required(self) -> list[str]:
        return [r for r in REQUIRED_ROLES if r not in self.roles]

    def bone_dir(self, role: str, child_role: str | None) -> np.ndarray | None:
        i = self.roles.get(role)
        if i is None:
            return None
        if child_role and child_role in self.roles:
            d = self.rest[self.roles[child_role]] - self.rest[i]
        else:
            d = self.tails[i] - self.rest[i]
        n = np.linalg.norm(d)
        return d / n if n > 1e-6 else None

    def leg_length(self) -> float:
        total = 0.0
        for s in "LR":
            a, k, f = (self.roles.get(f"{r}_{s}") for r in ("leg", "knee", "ankle"))
            if None in (a, k, f):
                continue
            total = max(total, np.linalg.norm(self.rest[k] - self.rest[a]) + np.linalg.norm(self.rest[f] - self.rest[k]))
        return float(total) if total > 0 else 9.0

    def fk(
        self, rot: dict[str, np.ndarray], pos: dict[str, np.ndarray], n: int, only: set[int] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """World positions (n,B,3) and rotations (n,B,4) from local keys (bone name -> (n,4)/(n,3)).

        Handles parenting and inherit (付与) rotation/translation; IK is not solved
        here (callers key IK chains explicitly). ``only`` restricts the work to
        the given bones and their ancestors.
        """
        B = len(self.names)
        need = None
        if only is not None:
            need = set()
            stack = list(only)
            while stack:
                i = stack.pop()
                if i in need or i < 0:
                    continue
                need.add(i)
                stack.append(int(self.parents[i]))
                ip, _, r_, t_ = self.inherit[i]
                if (r_ or t_) and ip >= 0:
                    stack.append(ip)
        wp = np.zeros((n, B, 3))
        wr = np.zeros((n, B, 4))
        wr[..., 3] = 1.0
        eff_rot: dict[int, np.ndarray] = {}
        eff_pos: dict[int, np.ndarray] = {}
        ident = np.broadcast_to(quat.IDENTITY, (n, 4))
        zero = np.zeros((n, 3))
        for i in self.order:
            if need is not None and i not in need:
                continue
            name = self.names[i]
            lr = rot.get(name, ident)
            lp = pos.get(name, zero)
            ip, w, inh_r, inh_t = self.inherit[i]
            if inh_r and ip >= 0 and ip in eff_rot and w != 0:
                lr = quat.mul(lr, quat.scale_angle(eff_rot[ip], w))
            if inh_t and ip >= 0 and ip in eff_pos and w != 0:
                lp = lp + eff_pos[ip] * w
            eff_rot[i] = lr
            eff_pos[i] = lp
            p = self.parents[i]
            if 0 <= p < B:
                off = self.rest[i] - self.rest[p]
                wr[:, i] = quat.mul(wr[:, p], lr)
                wp[:, i] = wp[:, p] + quat.rotate(wr[:, p], off + lp)
            else:
                wr[:, i] = lr
                wp[:, i] = self.rest[i] + lp
        return wp, wr

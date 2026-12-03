"""Frozen analytic fields and their contour intersections with the square."""

from dataclasses import dataclass
import math

import numpy as np
from numpy.polynomial import Polynomial

FAMILIES = ("sharp", "smooth", "texture", "strip", "curved", "heterogeneous", "polynomial")
SEED_BANKS = {"development": range(64), "confirmatory": range(1000, 1100)}


def real_roots(a, b, c):
    if abs(a) <= 1e-14 * max(abs(b), abs(c), 1):
        return [-c/b] if b != 0 else []
    discriminant = b*b-4*a*c
    if discriminant < 0:
        return []
    q = -(b + math.copysign(math.sqrt(discriminant), b))/2
    return [q/a, c/q] if q != 0 else [0.]


@dataclass(frozen=True)
class Target2D:
    family: str
    orientation: float = 0.
    translation: tuple = (0., 0.)
    transition_width: float = .125
    frequency: float = 8.
    phase: float = .37
    structure_width: float = .125
    curvature: float = .3
    background: float = .2
    foreground: float = .8
    seed: int = 0
    bank: str = "development"

    def __post_init__(self):
        if (self.family not in FAMILIES or self.bank not in SEED_BANKS or
                self.seed not in SEED_BANKS[self.bank] or len(self.translation) != 2 or
                not all(math.isfinite(x) for x in (self.orientation, *self.translation, self.transition_width,
                                                  self.frequency, self.phase, self.structure_width, self.curvature)) or
                not (0 <= self.background <= 1 and 0 <= self.foreground <= 1) or
                min(self.transition_width, self.structure_width, self.frequency) <= 0):
            raise ValueError("Invalid analytic target configuration")

    def frame(self, transpose=False):
        normal = np.array([math.cos(self.orientation), math.sin(self.orientation)])
        tangent = np.array([-normal[1], normal[0]])
        origin = np.asarray(self.translation)
        return (normal[::-1], tangent[::-1], origin[::-1]) if transpose else (normal, tangent, origin)

    def evaluate(self, points):
        points = np.asarray(points, dtype=np.float64)
        normal, tangent, origin = self.frame()
        delta = points-origin
        v, u = delta @ normal, delta @ tangent
        if self.family == "sharp":
            z = v >= 0
        elif self.family == "smooth":
            s = np.clip(v/self.transition_width+.5, 0, 1)
            z = s*s*(3-2*s)
        elif self.family == "texture":
            z = .5*(1+np.cos(np.pi*self.frequency*v+self.phase))
        elif self.family in ("strip", "curved"):
            level = v-self.curvature*u*u if self.family == "curved" else v
            z = np.abs(level) <= self.structure_width/2
        elif self.family == "heterogeneous":
            z = np.where(v < 0, .20+.18*(u/(1+np.abs(u))),
                         .55+.30*np.cos(np.pi*self.frequency*u+self.phase))
        else:
            x, y = points.T
            z = .15+.18*x*x+.27*y*y+.09*x*y+.12*x
        return self.background + (self.foreground-self.background)*z

    @property
    def levels(self):
        if self.family in ("sharp", "heterogeneous"):
            return (0.,)
        if self.family == "smooth":
            return (-self.transition_width/2, self.transition_width/2)
        if self.family in ("strip", "curved"):
            return (-self.structure_width/2, self.structure_width/2)
        return ()

    def slice_roots(self, x, transpose=False, normal_axis=False):
        if not self.levels:
            return []
        normal, tangent, origin = self.frame(transpose)
        if normal_axis:
            normal, tangent, origin = normal[::-1], tangent[::-1], origin[::-1]
        curvature = self.curvature if self.family == "curved" else 0.
        delta = x-origin[0]
        u = tangent[0]*delta
        a = -curvature*tangent[1]**2
        b = normal[1]-2*curvature*u*tangent[1]
        c = normal[0]*delta-curvature*u*u
        return [y+origin[1] for level in self.levels for y in real_roots(a, b, c-level)]

    def sweep_breaks(self, transpose=False):
        # Intersections with top/bottom edges include all vertical straight
        # jumps. For curved bands also split where two slice roots coalesce.
        roots = self.slice_roots(-1., transpose, normal_axis=True)
        roots += self.slice_roots(1., transpose, normal_axis=True)
        if self.family == "curved":
            normal, tangent, origin = self.frame(transpose)
            a = -self.curvature*tangent[1]**2
            if abs(a) > 1e-14:
                d = Polynomial([-origin[0], 1.])
                b = normal[1]-2*self.curvature*tangent[0]*tangent[1]*d
                for level in self.levels:
                    c = normal[0]*d-self.curvature*(tangent[0]*d)**2-level
                    roots.extend(float(z.real) for z in (b*b-4*a*c).roots() if abs(z.imag) < 1e-12)
        return roots


def realize(family, seed, bank="development", **overrides):
    if bank not in SEED_BANKS or seed not in SEED_BANKS[bank]:
        raise ValueError("Seed does not belong to the requested bank")
    rng = np.random.default_rng(seed)
    params = dict(orientation=float(rng.uniform(0, np.pi)),
                  translation=tuple(rng.uniform(-.16, .16, 2)), phase=float(rng.uniform(0, 2*np.pi)))
    return Target2D(family, seed=seed, bank=bank, **(params | overrides))


def fixtures():
    return (
        realize("sharp", 0, orientation=.57),
        realize("smooth", 1, orientation=.81),
        realize("texture", 2, orientation=1.12, frequency=16.),
        realize("strip", 3, orientation=.24, structure_width=.0625),
        realize("curved", 4, orientation=.68, structure_width=.075, curvature=.6),
        realize("heterogeneous", 5, orientation=.41),
        realize("polynomial", 6),
    )

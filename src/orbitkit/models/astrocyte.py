# SPDX-FileCopyrightText: 2026 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from typing_extensions import override

import orbitkit.symbolic.primitives as sym
from orbitkit.models import Model
from orbitkit.models.rate_functions import HillRate, LinearRationalRate, RateFunction
from orbitkit.typing import Array2D

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import DTypeLike

log = logging.getLogger(__name__)


# {{{ LiRinzel model


@dataclass(frozen=True)
class LiRinzelParameter:
    """Parameters for the astrocyte calcium model from [LiRinzel1994]_."""

    # [Ca] equation
    InsP3: float
    """:math:`\text{InsP}_3` concentration (microM)."""

    c_0: float
    """Total free calcium per cytosolic volume (microM)."""
    c_1: float
    """Volume ratio between the endoplasmic reticulum and cytosol."""

    v_1: float
    """Maximum :math:`\text{InsP}_3 R` permeability (Hz)."""
    v_2: float
    """Maximum leak permeability (Hz)."""
    v_3: float
    """Maximum pump rate (Hz)."""
    k_3: float
    r"""The dissociation constant of :math:`\text{Ca}^{2+}` to the pump (microM)."""

    # [h] equation
    a_2: float
    """The on-rate for :math:`\text{Ca}^{2+}` binding to the inactivation site
    (Hz)."""


@dataclass(frozen=True)
class LiRinzel(Model):
    r"""Right-hand side of an model from Equation (6) in [LiRinzel1994]_.

    .. math::

        \begin{aligned}
        \frac{\mathrm{d} C}{\mathrm{d} t} & =
            c_1 v_1 m_\infty^3(I) n_\infty^3(C) h^3 (C_{\text{ER}} - C)
            + c_1 v_2 (C_{\text{ER}} - C)
            - v_3 \frac{C^2}{C^2 + k_3^2}, \\
        \frac{\mathrm{d} h}{\mathrm{d} t} & =
            \frac{h_\infty(C, I) - h_i}{\tau_h(C, I)},
        \end{aligned}

    where :math:`C` is the cytosolic :math:`\text{Ca}^{2+}` concentration
    and :math:`h` is a slow inactivation variable. The additional variables
    are given by

    .. math::

        C_{\text{ER}}(C) = \frac{c_0 - C}{c_1},
        I = \text{InsP}_3.

    We note that, following [LiRinzel1994]_, :math:`C` has units of micromolars
    and :math:`h` is dimensionless. The remaining parameters are documented in
    :class:`LiRinzelParameter`.

    .. [LiRinzel1994] Y.-X. Li, J. Rinzel,
        *Equations for :math:`\text{InsP}_3` Receptor-Mediated
        :math:`[\text{Ca}^{2+}]_i` Oscillations Derived From a Detailed
        Kinetic Model: A Hodgkin-Huxley Like Formalism*,
        Journal of Theoretical Biology, Vol. 166, pp. 461--473, 1994,
        `doi:10.1006/jtbi.1994.1041 <https://doi.org/10.1006/jtbi.1994.1041>`__.
    """

    param: LiRinzelParameter
    """Parameters in the Li-Rinzel model."""

    minf: RateFunction
    r"""Steady-state activation function :math:`m_\infty(I)`."""
    ninf: RateFunction
    r"""Steady-state activation function :math:`n_\infty(C)`."""
    Q2: RateFunction
    """Rate function for the inactivation variable :math:`h`."""

    @property
    @override
    def variables(self) -> tuple[str, ...]:
        return ("C", "h")

    @override
    def evaluate(
        self, t: sym.Expression, *args: sym.MatrixSymbol
    ) -> tuple[sym.Expression, ...]:
        C, h = args
        param = self.param

        # NOTE: Equations (6) and (7) in [LiRinzel1994].
        C_ER = (param.c_0 - C) / param.c_1
        V_1 = param.v_1 * param.c_1
        V_2 = param.v_2 * param.c_1
        V_3 = param.v_3
        IP3 = param.InsP3

        minf = self.minf(IP3) * self.ninf(C)

        Q2 = self.Q2(IP3)
        hinf = Q2 / (Q2 + C)
        tau = 1 / (param.a_2 * (Q2 + C))

        return (
            V_1 * minf**3 * h**3 * (C_ER - C)
            + V_2 * (C_ER - C)
            - V_3 * sym.hill2(C, param.k_3),
            (hinf - h) / tau,
        )


# }}}


# {{{{ DePitta model


@dataclass(frozen=True)
class DePittaParameter:
    r"""Parameters used in the De Pittà model described in Table 1 from [DePitta2009]_.

    These parameters are mainly an extension of :class:`LiRinzelParameter` with
    different names. In particular, :math:`r_C \equiv v_1`, :math:`r_L \equiv v_2`,
    :math:`v_{ER} \equiv v_3` and :math:`k_{ER} \equiv k_3`.
    """

    # [Ca] equation
    c_0: float
    """Total free calcium per cytosolic volume (microM)."""
    c_1: float
    """Ratio between the endoplasmic reticulum (ER) volume and cytosol volume."""

    r_C: float
    r"""Maximum :math:`\text{InsP}_3\text{R}` rate (Hz)."""
    r_L: float
    r"""Maximum :math:`\text{Ca}^{2+}` leak from the ER (Hz)."""

    v_ER: float
    """Maximum rate of SERCA uptake (Hz)."""
    k_ER: float
    r"""SERCA :math:`\text{Ca}^{2+}` affinity (microM)."""

    # [h] equation
    a_2: float
    r""":math:`\text{IP}_3\text{R}` binding rate for :math:`\text{Ca}^{2+}` inhibition.
    (Hz).
    """

    # [InsP3] equation
    v_delta: float
    r"""Maximal rate of :math:`\text{IP}_3` production by PLCδ."""
    k_delta: float
    """Inhibition constant of PLCδ activity."""
    k_PLC: float
    r""":math:`\text{Ca}^{2+}` affinity of PLCδ."""

    v_3K: float
    r"""Maximal rate of degradation by :math:`\text{IP}_3\text{-3K}`."""
    k_D: float
    r""":math:`\text{Ca}^{2+}` affinity of :math:`\text{IP}_3\text{-3K}`."""
    k_3: float
    r""":math:`\text{IP}_3` affinity of :math:`\text{IP}_3\text{-3K}`."""

    r_5P: float
    """Maximal rate of degradation by IP-5P"""


@dataclass(frozen=True)
class DePitta(Model):
    r"""Right-hand side of the model from Equation (14) from [DePitta2009]_.

    This is a 3 equation extensio of :class:`LiRinzel`. The first two equations
    are the same and the third equation describes the evolution of the
    :math:`\text{IP}_3` concentration as

    .. math::

        \frac{\mathrm{d} I}{\mathrm{d} t} =
            \frac{v_\delta}{I + k_\delta} \mathrm{Hill}_2(C, K_{\text{PLC}\delta})
            - v_{3K} \mathrm{Hill}_4(C, K_D) \mathrm{Hill}_1(I, K_3)
            - r_{5P} I.

    .. [DePitta2009] M. De Pittà, M. Goldberg, V. Volman, H. Berry, E. Ben-Jacob,
        *Glutamate Regulation of Calcium and IP3 Oscillating and Pulsating
        Dynamics in Astrocytes*,
        Journal of Biological Physics, Vol. 35, pp. 383--411, 2009,
        `doi:10.1007/s10867-009-9155-y <https://doi.org/10.1007/s10867-009-9155-y>`__.
    """

    param: DePittaParameter
    """Parameters in the De Pittà model."""

    minf: RateFunction
    r"""Steady-state activation function :math:`m_\infty(I)`."""
    ninf: RateFunction
    r"""Steady-state activation function :math:`n_\infty(C)`."""
    Q2: RateFunction
    """Rate function for the inactivation variable :math:`h`."""

    @property
    @override
    def variables(self) -> tuple[str, ...]:
        return ("C", "h", "I")

    @override
    def evaluate(
        self, t: sym.Expression, *args: sym.MatrixSymbol
    ) -> tuple[sym.Expression, ...]:
        C, h, IP3 = args
        param = self.param

        # Equations (1-3) in [DePitta2009].
        C_ER = (param.c_0 - C) / param.c_1
        r_C = param.r_C * param.c_1
        r_L = param.r_L * param.c_1
        v_ER = param.v_ER

        minf = self.minf(IP3)
        ninf = self.ninf(C)

        # Equation (6) in [DePitta2009]
        Q2 = self.Q2(IP3)
        hinf = Q2 / (Q2 + C)
        tau = 1 / (param.a_2 * (Q2 + C))

        # Equation (14) from [DePitta2009]
        k_delta = param.k_delta
        v_delta = param.v_delta * k_delta
        k_PLC = param.k_PLC
        v_3K = param.v_3K
        k_D = param.k_D
        k_3 = param.k_3
        r_5P = param.r_5P

        return (
            r_C * minf**3 * ninf**3 * h**3 * (C_ER - C)
            + r_L * (C_ER - C)
            - v_ER * sym.hill2(C, param.k_ER),
            (hinf - h) / tau,
            v_delta / (IP3 + k_delta) * sym.hill2(C, k_PLC)
            - v_3K * sym.hill4(C, k_D) * sym.hill1(IP3, k_3)
            - r_5P * IP3,
        )


# }}}


# {{{ GlutamateDePitta model


@dataclass(frozen=True)
class GlutamateDePittaParameter(DePittaParameter):
    """Parameters for the glutamate-dependent extension from [DePitta2009]_."""

    beta: float
    """Hill function exponent (should be in :math:`[0.5, 1]`) according to
    Equation (16) in [DePitta2009]_.
    """
    v_beta: float
    """Maximal rate of :math:`\text{IP}_3` production by PLCβ."""
    k_R: float
    """Glutamate affinity of the receptor."""
    k_p: float
    """:math:`\text{Ca}^{2+}`/PKC-dependent inhibition factor."""
    k_pi: float
    """:math:`\text{Ca}^{2+}` affinity of PKC."""


@dataclass(frozen=True)
class GlutamateDePitta(DePitta):
    r"""An extension of :class:`DePitta` from [DePitta2009]_.

    This model extends :class:`DePitta` by adding another term to the
    :math:`\text{IP}_3` equation. It is given by

    .. math::

        v_\beta \mathrm{Hill}_{\beta}\left(
            \gamma(t),
            K_R + K_p \mathrm{Hill}(C, K_\pi)
        \right).
    """

    param: GlutamateDePittaParameter
    """Parameters in the glutamate-dependent De Pittà model."""

    gamma: Callable[[sym.Expression], sym.Expression]
    """Extracellular glutamate concentration at the astrocytic plasma membrane."""

    @override
    def evaluate(
        self, t: sym.Expression, *args: sym.MatrixSymbol
    ) -> tuple[sym.Expression, ...]:
        C, h, IP3 = args
        eqs = super().evaluate(t, C, h, IP3)

        # Equation (20) in [DePitta2009]
        param = self.param
        beta = param.beta
        v_beta = param.v_beta
        k_R = param.k_R
        k_p = param.k_p
        k_pi = param.k_pi

        return (
            eqs[0],
            eqs[1],
            v_beta * sym.hill(self.gamma(t), k_R + k_p * sym.hill1(C, k_pi), beta)
            + eqs[2],
        )


# }}}


# {{{ Lallouette model


@dataclass(frozen=True)
class LallouetteParameter:
    """Parameters for the De Pittà model using the naming convention from
    [Lallouette2014]_.

    The corresponding :class:`DePittaParameter` for use with the :class:`DePitta`
    model can be obtained using :meth:`to_de_pitta`. Note that the model in
    [Lallouette2014]_ also includes a diffusion term, so it is not completely
    equivalent.
    """

    # NOTE: these are in the same order as in Table 1
    # FIXME: the DePitta model eats a few of the parameters inside the rate
    # functions it has. Maybe that's not the best API if we want to move from
    # one notation to another.. In this case, the d_i variables are ignored

    # IP3R kinetics

    # d1: float
    O_2: float
    r"""Inactivating :math:`\mathrm{Ca}^{2+}` binding rate (1/microM/s)."""
    # d2: float
    # d3: float
    # d5: float

    # Calcium fluxes

    C_T: float
    r"""Total ER :math:`\mathrm{Ca}^{2+}` content (microM)."""
    rho_A: float
    """ER-to-cytoplasm volume ratio."""
    Omega_C: float
    r"""Maximal :math:`\mathrm{Ca}^{2+}` release rate by
    :math:`\mathrm{IP}_3\mathrm{R}`\ s (Hz).
    """
    Omega_L: float
    r"""Maximal :math:`\mathrm{Ca}^{2+}` leak rate (Hz)."""
    O_P: float
    r"""Maximal :math:`\mathrm{Ca}^{2+}` update rate (microM/s)."""
    K_P: float
    r""":math:`\mathrm{Ca}^{2+}` affinity of SERCA pumps (microM)."""

    # IP3 production

    O_delta: float
    r"""Maximal rate of :math:`\mathrm{IP}_3` production by
    PLC:math:`\delta` (microM/s).
    """
    K_delta: float
    r""":math:`\mathrm{Ca}^{2+}` affinity of PLC:math:`\delta` (microM)."""
    kappa_delta: float
    r"""Inhibiting :math:`\mathrm{IP}_3` affinity of PLC:math:`\delta` (microM)."""

    # IP3 degradation

    Omega_5P: float
    r"""Maximal rate of :math:`\mathrm{IP}_3` degradation by IP-5P (Hz)."""
    O_3K: float
    r"""Maximal rate of :math:`\mathrm{IP}_3` degradation by
    :math:`\mathrm{IP}_3`-3K (microM/s)."""
    K_D: float
    r""":math:`\mathrm{Ca}^{2+}` affinity of :math:`\mathrm{IP}_3`-3K (microM)."""
    K_3K: float
    r""":math:`\mathrm{IP}_3` affinity of :math:`\mathrm{IP}_3`-3K (microM)."""

    # IP3 diffusion

    F: float
    r"""GJC :math:`\mathrm{IP}_3` permeability (Hz)."""
    I_theta: float
    r"""Threshold :math:`\mathrm{IP}_3` gradient for diffusion."""
    omega_I: float
    """Scaling factor for diffusion."""
    I_bias: float
    r""":math:`\mathrm{IP}_3` bias."""

    def to_de_pitta(self) -> DePittaParameter:
        """Convert the parameters to a :class:`DePittaParameter`.

        Note that some of the parameters (like :math:`d_i`) are included in the
        class itself, so cannot be reproduced here.
        """
        return DePittaParameter(
            c_0=self.C_T,
            c_1=self.rho_A,
            r_C=self.Omega_C,
            r_L=self.Omega_L,
            v_ER=self.O_P,
            k_ER=self.K_P,
            a_2=self.O_2,
            v_delta=self.O_delta,
            k_delta=self.kappa_delta,
            k_PLC=self.K_delta,
            v_3K=self.O_3K,
            k_D=self.K_D,
            k_3=self.K_3K,
            r_5P=self.Omega_5P,
        )


@dataclass(frozen=True)
class Lallouette(Model):
    """Right-hand side of the model from Equations (1-3) in [Lallouette2014]_

    .. [Lallouette2014] J. Lallouette, M. De Pittà, E. Ben-Jacob, H. Berry,
        *Sparse Short-Distance Connections Enhance Calcium Wave Propagation in a
        3D Model of Astrocyte Networks*,
        Frontiers in Computational Neuroscience, Vol. 8, 2014,
        `doi:10.3389/fncom.2014.00045 <https://doi.org/10.3389/fncom.2014.00045>`__.
    """

    param: LallouetteParameter
    """Parameters in the Lallouette model."""

    points: Array2D | sym.MatrixSymbol
    """The physical positions of the astrocyte cells. These are not used by the
    model itself, but have been used to construct the adjacency matrix :attr:`A`.
    """
    A: Array2D | sym.MatrixSymbol
    """The adjacency matrix for the astrocyte network."""

    minf: RateFunction
    r"""Steady-state activation function :math:`m_\infty(I)`."""
    ninf: RateFunction
    r"""Steady-state activation function :math:`n_\infty(C)`."""
    Q2: RateFunction
    r"""Rate function for the inactivation variable :math:`h`.

    Note that [Lallouette2014]_ expands :math:`h_\infty` and :math:`\Omega_h`,
    but their expression is equivalent to [DePitta2009]_, so we use the same
    :math:`Q_2(I)` rate function for them.
    """

    if __debug__:

        def __post_init__(self) -> None:
            assert isinstance(self.param, LallouetteParameter)

            if self.points.ndim != 2:
                raise ValueError(
                    f"'points' must have shape (npoints, dim): {self.points.shape}"
                )

            if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]:
                raise ValueError(f"adjacency matrix 'A' not square: {self.A.shape}")

    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    @override
    def variables(self) -> tuple[str, ...]:
        return ("C", "h", "I")

    @override
    def evaluate(
        self, t: sym.Expression, *args: sym.MatrixSymbol
    ) -> tuple[sym.Expression, ...]:
        C, h, IP3 = args
        param = self.param

        # See supplemental material S1-S3 for these expressions
        minf = self.minf(IP3)
        ninf = self.ninf(C)
        Q2 = self.Q2(IP3)

        Omega_C, C_T, rho_A = param.Omega_C, param.C_T, param.rho_A
        J_C = Omega_C * minf**3 * ninf**3 * h * (C_T - (1 + rho_A) * C)

        Omega_L = param.Omega_L
        J_L = Omega_L * (C_T - (1 + rho_A) * C)

        O_P, K_P = param.O_P, param.K_P
        J_P = O_P * sym.hill2(C, K_P)

        O_2 = param.O_2
        Omega_h = O_2 * (Q2 + C)
        h_inf = Q2 / (Q2 + C)

        O_delta, k_delta, K_delta = param.O_delta, param.kappa_delta, param.K_delta
        J_delta = O_delta * k_delta / (k_delta + IP3) * sym.hill2(C, K_delta)

        O_3K, K_D, K_3K = param.O_3K, param.K_D, param.K_3K
        J_3K = O_3K * sym.hill4(C, K_D) * sym.hill1(IP3, K_3K)

        Omega_5P = param.Omega_5P
        J_5P = Omega_5P * IP3

        # diffusion: See Equation 4
        F, omega_I, I_theta = param.F, param.omega_I, param.I_theta
        DeltaIP3 = IP3.reshape(1, IP3.size) - IP3.reshape(IP3.size, 1)
        J = (
            -F
            / 2
            * (1 + sym.tanh((sym.abs(DeltaIP3) - I_theta) / omega_I))
            * DeltaIP3
            / (sym.abs(DeltaIP3) + 1.0e-16)
        )
        J_diff = sym.Contract(sym.Product((self.A, J)), axes=(1,))  # ty: ignore[invalid-argument-type]

        return (
            J_C + J_L - J_P,
            Omega_h * (h_inf - h),
            J_delta - J_3K - J_5P + J_diff,
        )


def make_lallouette_mesh(
    n: int,
    dim: int,
    *,
    a: float = 1.0,
    a_mean: float = 0.0,
    a_std: float = 0.75,
    dtype: DTypeLike | None = None,
    rng: np.random.Generator | None = None,
) -> Array2D[np.floating[Any]]:
    """Generate lattice-based astrocyte networks from [Lallouette2014]_.

    :arg a: internode physical distance.
    :arg a_mean: the mean of the Gaussian noise added to the positions.
    :arg a_std: the standard deviation of the Gaussian noise added to the positions.
    """
    if rng is None:
        rng = np.random.default_rng()

    if n < 0:
        raise ValueError(f"'n' must be non-negative: {n}")

    if not 1 <= dim <= 3:
        raise ValueError(f"'dim' must be 1, 2, or 3: {dim}")

    if a < 0:
        raise ValueError(f"'a' length must be positive: {a}")

    if n == 0:
        return np.array((0, dim), dtype=dtype)

    x = a * np.arange(n)
    points = np.stack(np.meshgrid(*([x] * dim), indexing="ij"), axis=-1, dtype=dtype)

    noise = rng.normal(a_mean, a_std, size=points.shape).astype(dtype)
    points += noise

    return points.reshape(-1, dim)


# }}}

# {{{ parameters


def _make_li_rinzel_1994(InsP3: float) -> LiRinzel:
    # NOTE: See Table 1 in [LiRinzel1994]
    k_3 = 0.1
    c_1 = 0.185

    a_1 = 40.0 / k_3
    a_2 = 0.02 / k_3
    a_3 = 40.0 / k_3
    a_5 = 2.0 / k_3

    b_1 = 52.0
    b_2 = 0.2098
    b_3 = 377.36
    b_5 = 1.6468

    param = LiRinzelParameter(
        InsP3=InsP3,
        c_0=2.0,
        c_1=c_1,
        v_1=7.11 / (1 + c_1),
        v_2=0.13035 / (1 + c_1),
        v_3=9.0 * k_3,
        k_3=k_3,
        a_2=a_2,
    )

    return LiRinzel(
        param=param,
        minf=HillRate(b_1 / a_1, 1),
        ninf=HillRate(b_5 / a_5, 1),
        Q2=LinearRationalRate(b_2 / a_2, b_1 / a_1, b_3 / a_3),
    )


def _make_de_pitta_2009(
    k_ER: float,
    v_delta: float,
    r_5P: float,
    v_beta: float,
    gammas: tuple[float, float],
) -> GlutamateDePitta:
    def gamma(t: sym.Expression) -> sym.Expression:
        from pymbolic.primitives import Comparison, If

        phase = (t % 125.0) / 125.0  # ty: ignore[unsupported-operator]
        return If(Comparison(phase, ">", 0.5), gammas[1], gammas[0])

    param = GlutamateDePittaParameter(
        c_0=2.0,
        c_1=0.185,
        r_C=6.0,
        r_L=0.11,
        v_ER=0.9,
        k_ER=k_ER,
        a_2=0.2,
        v_delta=v_delta,
        k_PLC=0.1,
        k_delta=1.5,
        r_5P=r_5P,
        v_3K=2,
        k_D=0.7,
        k_3=1.0,
        beta=0.7,
        v_beta=v_beta,
        k_R=1.3,
        k_p=10.0,
        k_pi=0.6,
    )

    d1 = 0.13
    d2 = 1.049
    d3 = 0.9434
    d5 = 0.08234

    return GlutamateDePitta(
        param=param,
        minf=HillRate(d1, 1),
        ninf=HillRate(d5, 1),
        Q2=LinearRationalRate(d2, d1, d3),
        gamma=gamma,
    )


def _make_lallouette_2014() -> Lallouette:
    param = LallouetteParameter(
        O_2=0.2,
        C_T=2.0,
        rho_A=0.185,
        Omega_C=6,
        Omega_L=0.11,
        O_P=0.9,
        K_P=0.05,
        O_delta=0.7,
        K_delta=0.1,
        kappa_delta=1.5,
        Omega_5P=0.21,
        O_3K=4.5,
        K_D=1.0,
        K_3K=0.7,
        F=2.0,
        I_theta=0.3,
        omega_I=0.05,
        I_bias=2.0,
    )

    d1 = 0.13
    d2 = 1.049
    d3 = 0.9434
    d5 = 0.08234

    from orbitkit.adjacency import generate_adjacency_astrocyte_lattice

    rng = np.random.default_rng(seed=0)
    points = make_lallouette_mesh(5, 2, rng=rng)
    A = generate_adjacency_astrocyte_lattice(points, variant="regular-degree", rng=rng)

    return Lallouette(
        param=param,
        points=points,
        A=A,
        minf=HillRate(d1, 1),
        ninf=HillRate(d5, 1),
        Q2=LinearRationalRate(d2, d1, d3),
    )


ASTROCYTE_MODEL: Final = {
    "LiRinzel1994Figure3": _make_li_rinzel_1994(0.4),
    "DePitta2009Figure12am": _make_de_pitta_2009(0.1, 0.02, 0.04, 0.2, (0.002, 5.0)),
    "DePitta2009Figure12fm": _make_de_pitta_2009(0.05, 0.05, 0.05, 0.5, (0.001, 6.0)),
    "Lallouette2014": _make_lallouette_2014(),
}


def get_registered_parameters() -> tuple[str, ...]:
    return tuple(ASTROCYTE_MODEL)


def make_model_from_name(name: str) -> Model:
    return ASTROCYTE_MODEL[name]


# }}}

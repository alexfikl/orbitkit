# SPDX-FileCopyrightText: 2025 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from dataclasses import field
from typing import Any, TypeAlias

import numpy as np
import pymbolic.primitives as prim
from pymbolic.mapper.stringifier import StringifyMapper as StringifyMapperBase
from typing_extensions import override

from orbitkit.typing import ArrayND

log = logging.getLogger(__name__)

Expression: TypeAlias = (
    int | float | complex | np.inexact | np.integer | prim.ExpressionNode
)
"""A union of allowable classes that can be part of an expression."""
ArrayExpression: TypeAlias = Expression | np.ndarray[tuple[int, ...], np.dtype[Any]]
"""An expression that can also be an array of expressions."""


# {{{ expressions


Variable = prim.Variable
"""See :class:`pymbolic.primitives.Variable`."""
Quotient = prim.Quotient
"""See :class:`pymbolic.primitives.Quotient`."""
Product = prim.Product
"""See :class:`pymbolic.primitives.Product`."""
Sum = prim.Sum
"""See :class:`pymbolic.primitives.Sum`."""
Call = prim.Call
"""See :class:`pymbolic.primitives.Call`."""


@prim.expr_dataclass()
class ExpressionNode(prim.ExpressionNode):
    """A base class for ``orbitkit``-specific expression nodes."""

    @override
    def make_stringifier(
        self,
        originating_stringifier: StringifyMapperBase[Any] | None = None,
    ) -> StringifyMapperBase[Any]:
        from orbitkit.symbolic.mappers import StringifyMapper

        return StringifyMapper()  # ty: ignore[invalid-explicit-return]


@prim.expr_dataclass()
class EinsteinSummation(ExpressionNode):
    """Describes a general Einstein summation between multiple terms.

    .. note::

        Note that this does not check if the given expression evaluates to a
        tensor where all of these indices are valid.
    """

    subscripts: str
    """Description of indices to sum. The indices must be a comma separated list
    for each of of the ``operands``. An optional ``->`` can be included to
    label the output indices.
    """
    operands: tuple[Expression, ...]


def einsum(subscripts: str, *operands: Expression) -> EinsteinSummation:
    """Construct a :class:`EinsteinSummation`."""

    if "->" in subscripts:
        inputs, _ = subscripts.split("->")
    else:
        inputs = subscripts

    if len(inputs.split(",")) != len(operands):
        raise ValueError(
            "'operands' do not match those provided in 'subscripts': "
            f"got {len(operands)} operands for '{subscripts}'"
        )

    return EinsteinSummation(subscripts, operands)


# FIXME: contract and dot product are just `EinsteinSummation` special cases


@prim.expr_dataclass()
class Contract(ExpressionNode):
    """Describes a tensor contraction (i.e. a sum along the given axes).

    .. note::

        Note that this does not check if the given expression evaluates to a
        tensor where all of these axes are valid.
    """

    aggregate: Expression
    axes: tuple[int, ...]
    """A tuple of axes to contract along."""


@prim.expr_dataclass()
class DotProduct(ExpressionNode):
    """Describes a standard dot product.

    .. note::

        This expression node does not check if the left and right operands evaluate
        to two tensors with appropriate dimensions for this dot product.

    .. warning::

        In most cases, this is assumed to have :func:`numpy.dot` semantics, i.e.
        it translates to an inner product for vectors, a matrix product for
        matrices, etc.
    """

    left: ArrayND[Any] | Expression
    right: ArrayND[Any] | Expression


@prim.expr_dataclass()
class Reshape(ExpressionNode):
    """Describes a reshaping operations on an n-dimensional array.

    .. note::

        This expression node does not check that the operand can be reshaped to
        the new shape. This will be done at code generation time.
    """

    aggregate: Expression
    shape: tuple[int, ...]
    """A tuple of integers describing the new shape. A single ``-1`` is allowed
    to expand the remaining dimensions."""

    @property
    def ndim(self) -> int:
        """Number of dimensions in the reshaped array."""
        return len(self.shape)


@prim.expr_dataclass()
class MatrixSymbol(Variable):
    """A :class:`~pymbolic.primitives.Variable` that represents an
    n-dimensional array.
    """

    shape: tuple[int, ...]
    """The shape of the symbolic array."""

    @property
    def size(self) -> int:
        import math

        return math.prod(self.shape)

    @property
    def ndim(self) -> int:
        """Number of dimensions in the symbolic array."""
        return len(self.shape)

    def reshape(self, *shape: int) -> Reshape:
        """Reshape the array into the new *shape*."""

        known_shape = [d for d in shape if d != -1]
        if len(shape) - len(known_shape) > 1:
            raise ValueError(f"can only specify one unknown (-1) dimension: {shape}")

        size = np.prod(self.shape)
        new_size = np.prod(known_shape)
        has_one = len(known_shape) != len(shape)

        if (has_one and size % new_size != 0) or (not has_one and size != new_size):
            raise ValueError(f"cannot reshape array of size {size} into shape {shape}")

        return Reshape(self, shape)


# }}}


# {{{ functions


@prim.expr_dataclass()
class Function(Variable):
    r"""A known special function (e.g. :math:`\sin`, etc.)."""


abs = Function("abs")  # ruff:ignore[builtin-variable-shadowing]
"""Absolute value."""
sin = Function("sin")
"""The sine function."""
cos = Function("cos")
"""The cosine function."""
exp = Function("exp")
"""The exponential function."""
tanh = Function("tanh")
"""The hyperbolic tangent function."""
sech = Function("sech")
"""The hyperbolic secant function."""
gamma = Function("gamma")
"""The Gamma function."""


def hill(x: Expression, c: Expression, n: Expression) -> Expression:
    return x**n / (x**n + c**n)


def hill1(x: Expression, c: Expression) -> Expression:
    return hill(x, c, 1)


def hill2(x: Expression, c: Expression) -> Expression:
    return hill(x, c, 2)


def hill4(x: Expression, c: Expression) -> Expression:
    return hill(x, c, 4)


# }}}


# {{{ delay kernels


@prim.expr_dataclass()
class DelayKernel(ExpressionNode):
    """A general delay kernel for distributed delay equations."""

    @property
    def avg(self) -> Expression:
        raise AttributeError(f"kernel {self} does not define an average delay")

    @property
    def mass(self) -> Expression:
        raise AttributeError(f"kernel {self} does not define a mass")


@prim.expr_dataclass()
class ZeroDelayKernel(DelayKernel):
    """A dummy kernel that gives no delay."""

    @property
    @override
    def avg(self) -> Expression:
        return 0

    @property
    @override
    def mass(self) -> Expression:
        return 1


@prim.expr_dataclass()
class DiracDelayKernel(DelayKernel):
    r"""A delay kernel based on the Dirac distribution.

    .. math::

        \mathrm{Dirac}(t; \tau) = \delta(t - \tau).
    """

    tau: Expression
    """Average delay of the kernel."""

    @property
    @override
    def avg(self) -> Expression:
        return self.tau

    @property
    @override
    def mass(self) -> Expression:
        return 1


@prim.expr_dataclass()
class GammaDelayKernel(DelayKernel):
    r"""A delay kernel based on the Gamma distribution.

    .. math::

        \mathrm{Gamma}(t; p, \alpha) =
            \frac{\alpha^p}{\Gamma(p)} t^{p - 1} e^{-\alpha t}.

    The average delay is given by :math:`\tau = p / \alpha`.
    """

    p: float
    """Shape parameter of the distribution."""
    alpha: Expression
    """Rate parameter of the distribution."""

    @property
    @override
    def avg(self) -> Expression:
        return self.p / self.alpha

    @property
    @override
    def mass(self) -> Expression:
        return 1


@prim.expr_dataclass()
class WeakGammaDelayKernel(GammaDelayKernel):
    """The :class:`GammaDelayKernel` with :math:`p = 1`."""

    p: float = field(init=False)

    def __init__(self, alpha: Expression) -> None:
        super().__init__(1, alpha)


@prim.expr_dataclass()
class StrongGammaDelayKernel(GammaDelayKernel):
    """The :class:`GammaDelayKernel` with :math:`p = 2`."""

    p: float = field(init=False)

    def __init__(self, alpha: Expression) -> None:
        super().__init__(2, alpha)


@prim.expr_dataclass()
class UniformDelayKernel(DelayKernel):
    r"""A delay kernel based on the uniform distribution.

    .. math::

        \mathrm{Uniform}(t; \epsilon, \tau) =
        \begin{cases}
        \dfrac{1}{2 \epsilon \tau}, &
            \quad (1 - \epsilon) \tau < t < (1 + \epsilon) \tau, \\
        0, & \quad \text{otherwise}.
        \end{cases}
    """

    epsilon: Expression
    """Parameter controlling the width of the plateau."""
    tau: Expression
    """Average delay of the kernel."""

    @property
    @override
    def avg(self) -> Expression:
        return self.tau

    @property
    @override
    def mass(self) -> Expression:
        return 1


@prim.expr_dataclass()
class TriangularDelayKernel(DelayKernel):
    r"""A delay kernel based on the triangular distribution.

    .. math::

        \mathrm{Triangular}(t; \epsilon, \tau) =
        \begin{cases}
        \dfrac{t - (1 - \epsilon) \tau}{(\epsilon \tau)^2}, &
            \quad (1 - \epsilon) \tau < t < \tau, \\
        \dfrac{(1 + \epsilon) \tau - t}{(\epsilon \tau)^2}, &
            \quad \tau \le t < (1 + \epsilon) \tau, \\
        0, & \quad \text{otherwise}.
        \end{cases}
    """

    epsilon: Expression
    """Parameter controlling the width of the base of the triangle."""
    tau: Expression
    """Average delay of the kernel."""

    @property
    @override
    def avg(self) -> Expression:
        return self.tau

    @property
    @override
    def mass(self) -> Expression:
        return 1


@prim.expr_dataclass()
class TriangularDerivativeDelayKernel(DelayKernel):
    r"""A delay kernel based on the a derivative of the triangular distribution.

    .. warning::

        This kernel is not a probability distribution (it has a zero mass). It
        should not be used in equations without careful consideration. It is
        mainly here to allow defining the linear chain trick for the
        :class:`TriangularDelayKernel`.

    .. math::

        \mathrm{TriangularD}(t; \epsilon, \tau) =
        \frac{\tau}{(\epsilon \tau)^2}
        \begin{cases}
        -1, & \quad t \in [(1 - \epsilon) \tau, \tau], \\
        +1, & \quad t \in [\tau, (1 + epsilon) \tau], \\
        0, & \quad \text{otherwise}.
        \end{cases}

    This kernel was obtained from taking the derivative of :math:`(h \ast y)(t)`,
    where :math:`h` is the triangular kernel and gathering up the remaining
    integral terms.
    """

    epsilon: Expression
    """Parameter controlling the width of the base of the triangle."""
    tau: Expression
    """Average delay of the kernel."""

    @property
    @override
    def avg(self) -> Expression:
        return self.tau

    @property
    @override
    def mass(self) -> Expression:
        return 0


# }}}

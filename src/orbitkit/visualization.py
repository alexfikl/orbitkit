# SPDX-FileCopyrightText: 2025 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import enum
import logging
import pathlib
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np

from orbitkit.typing import Array1D, Array2D, Array3D, PathLike
from orbitkit.utils import BOOLEAN_STATES, on_ci

if TYPE_CHECKING:
    import matplotlib.pyplot as mp
    from matplotlib.artist import Artist
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import EventCollection
    from matplotlib.colorbar import Colorbar
    from matplotlib.image import AxesImage

log = logging.getLogger(__name__)

ColorTuple: TypeAlias = tuple[float, float, float]
"""An RGB color tuple with values in :math:`[0, 1]` denoting RGB values."""
RGB: TypeAlias = tuple[int, int, int]
"""An RGB color tuple with integer values in :math:`[0, 255]`."""
CIELAB: TypeAlias = tuple[float, float, float]
r"""An CIELAB ``(L*, a*, b*)`` tuple with values in
:math:`[0, 100] \times [-127, 127] \times [-127, 127]`.
"""

# {{{ load_scienceplots_styles


class Styles:
    def __init__(self, styles: dict[str, str]) -> None:
        self.styles = styles

    def get(self, styles: str | Sequence[str]) -> tuple[str, ...]:
        if isinstance(styles, str):
            styles = [styles]

        # NOTE: this silently does nothing if the styles are incorrectly named or
        # if scienceplots does not actually exist. This should be fine..
        return tuple(self.styles[style] for style in styles if style in self.styles)


def load_scienceplots_styles() -> Styles:
    from importlib.util import find_spec

    spec = find_spec("scienceplots")
    if spec is None:
        return Styles({})

    if spec.submodule_search_locations is None:
        return Styles({})

    styles_root = pathlib.Path(spec.submodule_search_locations[0]) / "styles"
    return Styles({f.stem: str(f) for f in styles_root.rglob("*") if f.is_file()})


# }}}


# {{{ set_plotting_defaults


def _check_usetex(*, s: bool) -> bool:
    try:
        import matplotlib
    except ImportError:
        return False

    try:
        return bool(matplotlib.checkdep_usetex(s))  # ty: ignore[missing-attribute]
    except AttributeError:
        # NOTE: simplified version from matplotlib
        # https://github.com/matplotlib/matplotlib/blob/ec85e725b4b117d2729c9c4f720f31cf8739211f/lib/matplotlib/__init__.py#L439=L456

        import shutil

        if shutil.which("tex") is None:
            return False

        if shutil.which("dvipng") is None:
            return False

        if shutil.which("gs") is None:  # ruff:ignore[needless-bool]
            return False

        return True


def set_plotting_defaults(
    mplstyle: pathlib.Path | str | None = None,
    *,
    use_tex: bool | None = None,
    dark: bool | None = None,
    savefig_format: str | None = None,
) -> None:
    """Set custom :mod:`matplotlib` parameters.

    These are mainly used in the tests and examples to provide a uniform style
    to the results using `SciencePlots <https://github.com/garrettj403/SciencePlots>`__.
    For other applications, it is recommended to use local settings (e.g. in
    `matplotlibrc`).

    :arg mplstyle: a path to a :mod:`matplotlib` style configuration file. If
        not provided, a default set is used.
    :arg use_tex: if *True*, LaTeX labels are enabled. By default, this checks
        if LaTeX is available on the system and only enables it if possible.
    :arg dark: if *True*, a dark default theme is selected instead of the
        default light one. If *None*, this takes its values from the ``ORBITKIT_DARK``
        boolean environment variable.
    :arg savefig_format: the format used when saving figures. By default, this
        uses the ``ORBITKIT_SAVEFIG`` environment variable and falls back to
        the :mod:`matplotlib` parameter ``savefig.format``.
    """
    if on_ci():
        return

    try:
        import matplotlib.pyplot as mp
    except ImportError:
        return

    # start off by resetting the defaults
    import matplotlib as mpl

    mpl.rcParams.update(mpl.rcParamsDefault)

    import os

    if use_tex is None:
        use_tex = "GITHUB_REPOSITORY" not in os.environ and _check_usetex(s=True)

    if not use_tex:
        log.warning("'use_tex' is disabled on this system.")

    if dark is None:
        tmp = os.environ.get("ORBITKIT_DARK", "off").lower()
        dark = BOOLEAN_STATES.get(tmp, False)

    if savefig_format is None:
        savefig_format = os.environ.get(
            "ORBITKIT_SAVEFIG", mp.rcParams["savefig.format"]
        ).lower()

    # NOTE: preserve existing colors (the ones in "science" are ugly)
    prop_cycle = mp.rcParams["axes.prop_cycle"]
    if "petroff10" in mp.style.available:
        mp.style.use("petroff10")
        prop_cycle = mp.rcParams["axes.prop_cycle"]

    scienceplots = load_scienceplots_styles()
    mp.style.use(scienceplots.get(["science", "ieee"]))

    if mplstyle is not None:
        mp.style.use(mplstyle)

        mp.rc("savefig", format=savefig_format)
        mp.rc("text", usetex=use_tex)
    else:
        mp.rc("figure", figsize=(8, 8), dpi=300)
        mp.rc("figure.constrained_layout", use=True)
        mp.rc("savefig", format=savefig_format)
        mp.rc("text", usetex=use_tex)
        mp.rc("legend", fontsize=20, frameon=True, fancybox=False, edgecolor="black")
        mp.rc("lines", linewidth=2, markersize=10)
        mp.rc("axes", labelsize=28, titlesize=28, grid=True, prop_cycle=prop_cycle)
        mp.rc("axes.grid", axis="both", which="both")
        mp.rc("xtick", labelsize=20, direction="in")
        mp.rc("ytick", labelsize=20, direction="in")
        mp.rc("xtick.major", size=6.5, width=1.5)
        mp.rc("ytick.major", size=6.5, width=1.5)
        mp.rc("xtick.minor", size=4.0)
        mp.rc("ytick.minor", size=4.0)

        if dark:
            # NOTE: this is the black color used by the sphinx-book theme
            black = "111111"
            gray = "28313D"
            mp.rc("text", color="white")
            mp.rc("axes", labelcolor="white", facecolor=gray, edgecolor="white")
            mp.rc("xtick", color="white")
            mp.rc("ytick", color="white")
            mp.rc("figure", facecolor=black, edgecolor=black)
            mp.rc("savefig", facecolor=black, edgecolor=black)


# }}}


# {{{ rgb2lab


def _srgb_oetf(R: float) -> float:
    # https://en.wikipedia.org/wiki/SRGB#Transfer_function_(%22gamma%22)
    return (R / 12.92) if R <= 0.04045 else ((R + 0.055) / 1.055) ** 2.4


def _srgb_oetf_inv(R: float) -> float:
    # https://en.wikipedia.org/wiki/SRGB#Transfer_function_(%22gamma%22)
    return (R * 12.92) if R <= 0.0031308 else (1.055 * R ** (1 / 2.4) - 0.055)


def _xyz_f(t: float) -> float:
    # https://en.wikipedia.org/wiki/CIELAB_color_space#From_CIE_XYZ_to_CIELAB
    delta = 6 / 29
    return (t ** (1 / 3)) if t > delta**3 else (t / (3 * delta**2) + 4 / 29)


def _xyz_f_inv(t: float) -> float:
    # https://en.wikipedia.org/wiki/CIELAB_color_space#From_CIELAB_to_CIEXYZ
    delta = 6 / 29
    return (t**3) if t > delta else (3 * delta**2 * (t - 4 / 29))


def rgb2lab(rgb: ColorTuple) -> CIELAB:
    """Convert from RGB to the CIELAB color space."""

    assert all(0 <= c <= 1.0 for c in rgb)

    # RGB to sRGB
    r = _srgb_oetf(rgb[0])
    g = _srgb_oetf(rgb[1])
    b = _srgb_oetf(rgb[2])

    # sRGB to XYZ
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041

    # XYZ to LAB (D65)
    fx = _xyz_f(x / 0.95047)
    fy = _xyz_f(y / 1.00000)
    fz = _xyz_f(z / 1.08883)

    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)

    return L, a, b


def lab2rgb(lab: CIELAB) -> ColorTuple:
    """Convert from the CIELAB color space to RGB."""
    L, a, b = lab

    # LAB to XYZ (D65)
    fy = (L + 16) / 116
    fx = a / 500 + fy
    fz = fy - b / 200

    x = _xyz_f_inv(fx) * 0.95047
    y = _xyz_f_inv(fy) * 1.00000
    z = _xyz_f_inv(fz) * 1.08883

    # XYZ to sRGB
    r = x * 3.2404542 - y * 1.5371385 - z * 0.4985314
    g = -x * 0.9692660 + y * 1.8760108 + z * 0.0415560
    b = x * 0.0556434 - y * 0.2040259 + z * 1.0572252

    # sRGB to RGB
    r = _srgb_oetf_inv(r)
    g = _srgb_oetf_inv(g)
    b = _srgb_oetf_inv(b)

    return r, g, b


# }}}


# {{{ rgb_lerp


def rgbf_lerp(from_color: ColorTuple, to_color: ColorTuple, fac: float) -> ColorTuple:
    """Linearly interpolate between *from_color* and *to_color*.

    Use :func:`rgbf_lerp_p` for a perceptually correct interpolation.
    """
    if len(from_color) != 3:
        raise ValueError(f"'from_color' should be a 3-tuple: {from_color}")

    if not 0 <= fac <= 1.0:
        raise ValueError(f"'fac' should be in [0, 1]: {fac}")

    assert all(0 <= c <= 1.0 for c in from_color)
    assert all(0 <= c <= 1.0 for c in to_color)
    return (
        (1 - fac) * from_color[0] + fac * to_color[0],
        (1 - fac) * from_color[1] + fac * to_color[1],
        (1 - fac) * from_color[2] + fac * to_color[2],
    )


def rgb_lerp(from_color: RGB, to_color: RGB, fac: float) -> RGB:
    """Linearly interpolate between *from_color* and *to_color*.

    Use :func:`rgb_lerp_p` for a perceptually correct interpolation.
    """
    result = rgbf_lerp(
        (from_color[0] / 255, from_color[1] / 255, from_color[2] / 255),
        (to_color[0] / 255, to_color[1] / 255, to_color[2] / 255),
        fac,
    )

    return (
        round(max(0, min(255, result[0]))),
        round(max(0, min(255, result[1]))),
        round(max(0, min(255, result[2]))),
    )


def rgbf_lerp_p(from_color: ColorTuple, to_color: ColorTuple, fac: float) -> ColorTuple:
    """Linearly interpolate between *from_color* and *to_color*.

    This function passes through the CIELAB color space to perceptually interpolate
    the colors for better results. For a straight interpolation in RGB space,
    use :meth:`rgbf_lerp`.

    :arg from_color: a 3-tuple of floating point numbers in [0, 1].
    :arg to_color: a 3-tuple of floating point numbers in [0, 1].
    :arg fac: a factor in [0, 1].
    """
    if len(from_color) != 3:
        raise ValueError(f"'from_color' should be a 3-tuple: {from_color}")

    if len(to_color) != 3:
        raise ValueError(f"'to_color' should be a 3-tuple: {to_color}")

    if not 0 <= fac <= 1.0:
        raise ValueError(f"'fac' should be in [0, 1]: {fac}")

    from_lab = rgb2lab(from_color)
    to_lab = rgb2lab(to_color)

    result = (
        (1 - fac) * from_lab[0] + fac * to_lab[0],
        (1 - fac) * from_lab[1] + fac * to_lab[1],
        (1 - fac) * from_lab[2] + fac * to_lab[2],
    )

    return lab2rgb(result)


def rgb_lerp_p(from_color: RGB, to_color: RGB, fac: float) -> RGB:
    """Linearly interpolate between *from_color* and *to_color*.

    This function passes through the CIELAB color space to perceptually interpolate
    the colors for better results. For a straight interpolation in RGB space,
    use :meth:`rgb_lerp`.

    :arg from_color: a 3-tuple of integers in [0, 255].
    :arg to_color: a 3-tuple of integers in [0, 255].
    :arg fac: a factor in [0, 1].
    """
    result = rgbf_lerp_p(
        (from_color[0] / 255, from_color[1] / 255, from_color[2] / 255),
        (to_color[0] / 255, to_color[1] / 255, to_color[2] / 255),
        fac,
    )

    return (
        round(max(0, min(255, result[0]))),
        round(max(0, min(255, result[1]))),
        round(max(0, min(255, result[2]))),
    )


# }}}


# {{{ to_color


def to_color(
    w: Array1D[np.floating[Any]],
    *,
    colormap: str = "turbo",
    vmin: float | None = -1.0,
    vmax: float | None = 1.0,
) -> tuple[str, ...]:
    """Map an array of numbers to a list of HEX values in the given colormap."""
    from matplotlib.colors import Normalize, to_hex
    from matplotlib.pyplot import get_cmap

    if vmin is None:
        vmin = np.min(w).item()

    if vmax is None:
        vmax = np.max(w).item()

    cmap = get_cmap(colormap)
    norm = Normalize(vmin=vmin, vmax=vmax)

    colors = cmap(norm(w))
    return tuple(to_hex(color).upper() for color in colors)


# }}}


# {{{ get_color_cycle


def get_color_cycle() -> tuple[str, ...]:
    """
    :return: current color cycle used by :mod:`matplotlib` line plots as individual
        hexadecimal strings.
    """
    import matplotlib.pyplot as mp

    return tuple(mp.rcParams["axes.prop_cycle"].by_key()["color"])


def get_rgb_color_cycle() -> tuple[ColorTuple, ...]:
    """
    :return: current color cycle used by :mod:`matplotlib` line plots as individual
        RGB 3-tuples with values in :math:`[0, 1]`.
    """
    from matplotlib.colors import hex2color

    return tuple(hex2color(color) for color in get_color_cycle())


# }}}


# {{{ figure context manager


def with_savefig_suffix(filename: PathLike) -> pathlib.Path:
    """Adds the default :mod:`matplotlib` ``savefig.format`` extension to the path."""
    filename = pathlib.Path(filename)

    ext = mp.rcParams["savefig.format"]
    return filename.with_suffix(f".{ext}").resolve()


@contextmanager
def figure(
    filename: PathLike | None = None,
    nrows: int = 1,
    ncols: int = 1,
    *,
    pane_fill: bool = False,
    projection: str | None = None,
    figsize: tuple[float, float] | None = None,
    **kwargs: Any,
) -> Generator[Any]:
    """A small wrapper context manager around :class:`matplotlib.figure.Figure`.

    :arg nrows: number of rows of subplots.
    :arg ncols: number of columns of subplots.
    :arg projection: a projection for all the axes in this figure, see
        :mod:`matplotlib.projections`.
    :arg figsize: the size of the resulting figure, set to
        ``(L * ncols, L * nrows)`` by default.
    :arg kwargs: Additional arguments passed to :func:`savefig`.
    :returns: the :class:`~matplotlib.figure.Figure` that was constructed. On exit
        from the context manager, the figure is saved to *filename* and closed.
    """
    import matplotlib.pyplot as mp

    fig = mp.figure()
    for i in range(nrows * ncols):
        fig.add_subplot(nrows, ncols, i + 1, projection=projection)

    # FIXME: get size of one figure
    if figsize is None:
        width, height = mp.rcParams["figure.figsize"]
        figsize = (width * ncols, height * nrows)
    fig.set_size_inches(*figsize)

    if projection == "3d":
        from mpl_toolkits.mplot3d.axes3d import Axes3D

        for ax in fig.axes:
            assert isinstance(ax, Axes3D)
            ax.xaxis.pane.fill = pane_fill  # ty: ignore[missing-attribute]
            ax.yaxis.pane.fill = pane_fill  # ty: ignore[missing-union-attribute]
            ax.zaxis.pane.fill = pane_fill

    try:
        yield fig
    finally:
        if projection == "3d":
            for ax in fig.axes:
                assert isinstance(ax, Axes3D)
                ax.set_box_aspect((4, 4, 4), zoom=1.1)

        if filename is not None:
            savefig(fig, filename, **kwargs)
        else:
            mp.show(block=True)

        mp.close(fig)


# }}}


# {{{ savefig wrapper


def savefig(
    fig: Any,
    filename: PathLike,
    *,
    bbox_inches: str = "tight",
    pad_inches: float = 0.075,
    normalize: bool = False,
    facecolor: str = "white",
    transparent: bool = False,
    overwrite: bool = True,
    **kwargs: Any,
) -> None:
    """A wrapper around :meth:`~matplotlib.figure.Figure.savefig`.

    :arg filename: a file name where to save the figure. If the file name does
        not have an extension, the default format from ``savefig.format`` is
        used.
    :arg normalize: if *True*, use :func:`slugify` to normalize the file name.
        Note that this will slugify any extensions as well and replace them
        with the default extension. If a certain extension is desired, it should
        probably be set in ``savefig.format``.
    :arg overwrite: if *True*, any existing files are overwritten.
    :arg kwargs: renaming arguments are passed directly to ``savefig``.
    """
    import matplotlib.pyplot as mp

    ext = mp.rcParams["savefig.format"]
    filename = pathlib.Path(filename)

    if normalize:
        from orbitkit.utils import slugify

        # NOTE: slugify(name) will clubber any prefixes, so we special-case a
        # few of them here to help out the caller
        if filename.suffix in {".png", ".jpg", ".jpeg", ".pdf", ".eps", ".tiff"}:
            filename = filename.with_stem(slugify(filename.stem))
        else:
            filename = filename.with_name(slugify(filename.name)).with_suffix(f".{ext}")

    if not filename.suffix:
        filename = filename.with_suffix(f".{ext}").resolve()

    if not overwrite and filename.exists():
        raise FileExistsError(f"output file '{filename}' already exists")

    bbox_extra_artists = []
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            bbox_extra_artists.append(legend)

    log.info("Saving '%s'", filename)
    fig.savefig(
        filename,
        bbox_extra_artists=tuple(bbox_extra_artists),
        bbox_inches="tight",
        pad_inches=pad_inches,
        facecolor=facecolor,
        transparent=transparent,
        **kwargs,
    )


# }}}


# {{{ axlines


def axhlines(
    ax: mp.Axes,
    x: Array1D[np.floating[Any]],
    *,
    dx: float = 0.0,
    linecolor: str = "w",
    linewidth: float | None = 1.5,
) -> None:
    """Create multiple horizontal lines at the *x* positions."""
    if linewidth is None or linewidth <= 0:
        return

    for j in range(x.size - 1):
        ax.axhline(x[j] + 0.5 * dx, color=linecolor, lw=linewidth)


def axvlines(
    ax: mp.Axes,
    y: Array1D[np.floating[Any]],
    *,
    dy: float = 0.0,
    linecolor: str = "w",
    linewidth: float | None = 1.5,
) -> None:
    """Create multiple vertical lines at the *y* positions."""
    if linewidth is None or linewidth <= 0:
        return

    for j in range(y.size - 1):
        ax.axvline(y[j] + 0.5 * dy, color=linecolor, lw=linewidth)


# }}}


# {{{ set_uniform_ticks


def set_uniform_ticks(
    ax: mp.Axes,
    x: Array1D[np.floating[Any]],
    *,
    which: str = "x",
    density: float = 1.0,
    labelsize: int | None = None,
    rotation: float | None = None,
) -> None:
    """Set uniform ticks in the axis.

    :arg which: can be one of "x", "y" or "both".
    :arg density: only ``density * x.size`` of  elements from *x* are used to
        set the ticks. This can be set to a negative value to keep the default
        ticks or a value in :math:`(0, 1]` to show a reduced number of ticks.
    """
    if density <= 0.0:
        return

    if density > 1.0:
        raise ValueError(f"'density' must be <= 1: {density}")

    n = x.size
    m = max(10, int(density * n))
    indices = np.linspace(0.0, n - 1, m, endpoint=True, dtype=np.int32)

    if which in {"x", "both"}:
        ax.set_xticks(x[indices], [f"{xi:.2f}" for xi in x[indices]])
        ax.tick_params(axis="x", rotation=rotation, labelsize=labelsize)

    if which in {"y", "both"}:
        ax.set_yticks(x[indices], [f"{xi:.2f}" for xi in x[indices]])
        ax.tick_params(axis="y", rotation=rotation, labelsize=labelsize)


# }}}


# {{{ make_colorbar_axes


def make_colorbar_axes(
    ax: mp.Axes,
    *,
    position: str = "right",
    size: str = "5%",
    pad: float = 0.1,
) -> mp.Axes:
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    divider = make_axes_locatable(ax)
    cax = divider.append_axes(position, size=size, pad=pad)

    return cax


# }}}


# {{{ make_alpha_line_collection


def plot_phase(
    ax: mp.Axes,
    x: Array1D[np.floating[Any]],
    y: Array1D[np.floating[Any]],
    *,
    alpha: Array1D[np.floating[Any]] | None = None,
    color: ColorTuple | None = None,
    linewidth: float = 1.0,
) -> Artist:
    if alpha is None:
        (line,) = ax.plot(x, y, color=color)
        return line

    if color is None:
        color, *_ = get_rgb_color_cycle()

    points = np.stack([x, y], axis=-1)
    segments = np.stack([points[:-1], points[1:]], axis=1)

    alphas = (alpha[1:] + alpha[:-1]) / 2.0

    amin = np.min(alphas)
    amax = np.max(alphas)
    alphas = (alphas - amin) / (amax - amin)

    rgba = np.zeros((alphas.size, 4))
    rgba[:, 0] = color[0]
    rgba[:, 1] = color[1]
    rgba[:, 2] = color[2]
    rgba[:, 3] = alphas

    from matplotlib.collections import LineCollection

    lc = LineCollection(segments, color=rgba, linewidth=linewidth)  # ty: ignore[invalid-argument-type]
    ax.add_collection(lc)
    ax.autoscale_view()

    return lc


# }}}


# {{{ heatmap


def heatmap(
    ax: mp.Axes,
    x: Array1D[np.floating[Any]],
    y: Array1D[np.floating[Any]],
    z: Array2D[np.number[Any]] | Array3D[np.number[Any]],
    *,
    cmap: str = "jet",
    alpha: float | Array2D[np.floating[Any]] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    linecolor: str = "w",
    xlinewidth: float | None = 1.0,
    ylinewidth: float | None = 1.0,
    xrotation: float = 45.0,
    tickdensity: float = 0.1,
    origin: Literal["upper", "lower"] = "lower",
) -> AxesImage:
    """Plot a heatmap for a given array.

    This is just a :func:`~matplotlib.pyplot.imshow` plot with some specific
    commands. In particular, it overlays a custom grid on top of the image
    that exactly corresponds to the "pixels" in *z*.
    """
    if x.ndim != 1:
        raise ValueError(f"'x' should be a 1-dimensional array: {x.shape}")

    if y.ndim != 1:
        raise ValueError(f"'y' should be a 1-dimensional array: {y.shape}")

    if z.ndim not in {2, 3}:
        raise ValueError(f"'z' should be a 2/3-dimensional array: {z.shape}")

    nx, ny = (*x.shape, *y.shape)
    if z.shape not in {(nx, ny), (nx, ny, 3)}:
        raise ValueError(f"incorrect data size: {z.shape} (expected ({nx}, {ny}))")

    if xlinewidth is not None and xlinewidth < 0:
        raise ValueError(f"'xlinewidth' should be non-negative: {xlinewidth}")

    if ylinewidth is not None and ylinewidth < 0:
        raise ValueError(f"'ylinewidth' should be non-negative: {ylinewidth}")

    if tickdensity > 1.0:
        raise ValueError(f"'tickdensity' must be <= 1: {tickdensity}")

    # make uniform grid for display
    xs = np.linspace(x[0], x[-1], nx)
    ys = np.linspace(y[0], y[-1], ny)

    # define extent
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    extent = (xs[0] - dx / 2, xs[-1] + dx / 2, ys[0] - dy / 2, ys[-1] + dy / 2)

    im = ax.imshow(
        z,
        extent=extent,
        interpolation="none",
        aspect="auto",
        cmap=cmap,
        alpha=alpha,
        vmin=vmin,
        vmax=vmax,
        origin=origin,
    )

    set_uniform_ticks(ax, xs, which="x", density=tickdensity, rotation=xrotation)
    set_uniform_ticks(ax, ys, which="y", density=tickdensity, rotation=xrotation)

    axvlines(ax, xs, dy=dx, linecolor=linecolor, linewidth=xlinewidth)
    axhlines(ax, ys, dx=dy, linecolor=linecolor, linewidth=ylinewidth)

    ax.set_box_aspect(1)
    ax.grid(visible=False, which="both")
    ax.tick_params(which="minor", length=0)

    return im


# }}}


# {{{ discrete_heatmap


def discrete_heatmap(
    ax: mp.Axes,
    x: Array1D[np.floating[Any]],
    y: Array1D[np.floating[Any]],
    z: Array2D[np.integer[Any]],
    *,
    cmap: str = "tab20",
    vmin: int | None = None,
    vmax: int | None = None,
) -> AxesImage:
    if vmin is None:
        vmin = np.min(z).item()

    if vmax is None:
        vmax = np.max(z).item()

    from matplotlib.colors import BoundaryNorm

    nlevels = vmax - vmin + 1
    bounds = np.arange(vmin - 0.5, vmax + 1.5, 1.0)
    norm = BoundaryNorm(bounds, ncolors=nlevels, clip=True)

    im = heatmap(
        ax,
        x,
        y,
        z,
        cmap=cmap,
        xlinewidth=0,
        ylinewidth=0,
        vmin=vmin,
        vmax=vmax,
    )
    im.set_norm(norm)

    return im


def discrete_colorbar(
    im: ScalarMappable,
    *,
    nlevels: int | Array1D[np.floating[Any]],
    ax: mp.Axes | None = None,
    shrink: float = 0.7,
) -> Colorbar:
    if ax is None:
        ax = getattr(im, "axes", None)

    if ax is None:
        raise ValueError(f"must pass axes for {type(im)} type")

    if isinstance(nlevels, int):
        nlevels = np.arange(nlevels, dtype=np.float64)
    assert not isinstance(nlevels, int)

    cbar = ax.figure.colorbar(im, ax=ax, shrink=shrink, ticks=nlevels)
    cbar.ax.set_yticklabels([str(i) for i in nlevels])

    return cbar


# }}}


# {{{ kymograph


def kymograph(
    ax: mp.Axes,
    t: Array1D[np.floating[Any]],
    z: Array2D[np.floating[Any]],
    *,
    cmap: str = "seismic",
    linecolor: str = "w",
    linewidth: float | None = None,
) -> ScalarMappable:
    """Plot a kymograph of the given array.

    This is essentially a 2D plot, where the x axis is time and the y axis
    is space, i.e. the components of *z*.

    :linewidth: if provided (and positive), a horizontal line is drawn between
        each component to better differentiate them.
    """

    if t.ndim != 1:
        raise ValueError(f"'t' should be a 1-dimensional array: {t.shape}")

    if z.ndim != 2:
        raise ValueError(f"'z' should be a 2-dimensional array: {z.shape}")

    n, _ = z.shape
    im = ax.imshow(
        z,
        aspect="auto",
        interpolation="none",
        origin="lower",
        cmap=cmap,
        extent=(t[0], t[-1], -0.5, n - 0.5),
    )

    if linewidth is not None and linewidth > 0.0:
        for i in range(1, n):
            ax.axhline(i - 0.5, color=linecolor, lw=linewidth)

    ax.grid(visible=False, which="both")

    return im


# }}}


# {{{ rastergram


def rastergram(
    ax: mp.Axes,
    t: Array1D[np.floating[Any]],
    y: Array2D[np.floating[Any]],
    *,
    height: float | None = None,
    distance: float | None = None,
    markerheight: float = 0.5,
    markerwidth: float | None = None,
) -> EventCollection:
    """Plot the rastergram for the given signal.

    This is a simple wrapper around :func:`matplotlib.pyplot.eventplot`.

    :arg height: required height of the peaks (see :func:`scipy.signal.find_peaks`).
    :arg distance: required minimal horizontal distance between the peaks
        (see :func:`scipy.signal.find_peaks`).
    """
    # {{{ find peaks

    from scipy.signal import find_peaks

    peaks = []
    for i in range(y.shape[0]):
        peaks_i, _ = find_peaks(y[i], height=height, distance=distance)
        peaks.append(t[peaks_i])

    # }}}

    # {{{ estimate linewidths and linelengths

    fig = ax.get_figure()
    if markerwidth is None and fig is not None:
        figwidth, figheight = fig.bbox.width / fig.dpi, fig.bbox.height / fig.dpi
        _, _, wfrac, _ = ax.get_position().bounds

        xmin, xmax = t[0], t[-1]
        ymin, ymax = -0.5, y.shape[0] - 0.5

        frac = figheight / figwidth / wfrac
        markerwidth = frac * markerheight * (xmax - xmin) / (ymax - ymin)

    # }}}

    evs = ax.eventplot(
        peaks,
        linelengths=markerheight,
        linewidths=markerwidth,
        color="black",
    )

    return evs


# }}}


# {{{ write_nx_from_adjacency


@enum.unique
class NetworkXLayout(enum.Enum):
    """Supported ``networkx``
    `layouts <https://networkx.org/documentation/stable/reference/drawing.html>`__.
    """

    Circular = enum.auto()
    """Position nodes on a circle."""
    ARF = enum.auto()
    """Attractive and Repulsive Forces (ARF) layout that improves the spring layout."""
    Bipartite = enum.auto()
    """Position nodes in two straight lines."""
    BFS = enum.auto()
    """Position nodes according to breadth-first search algorithm."""
    ForceAtlas2 = enum.auto()
    """Position nodes using the ForceAtlas2 force-directed layout algorithm."""
    KamadaKawai = enum.auto()
    """Position nodes using Kamada-Kawai path-length cost-function."""
    Planar = enum.auto()
    """Position nodes without edge intersections."""
    Shell = enum.auto()
    """Position nodes in concentric circles."""
    Spring = enum.auto()
    """Position nodes using Fruchterman-Reingold force-directed algorithm."""
    Spectral = enum.auto()
    """Position nodes using the eigenvectors of the graph Laplacian."""
    Spiral = enum.auto()
    """Position nodes in a spiral layout."""
    Multipartite = enum.auto()
    """Position nodes in layers of straight lines."""


def _weight_limits(w: Array1D[np.floating[Any]]) -> tuple[float, float]:
    wmin, wmax = float(np.min(w)), float(np.max(w))
    if wmax <= wmin:
        wmax = wmin + 1.0

    return wmin, wmax


def _scale_weight(
    w: Array1D[np.floating[Any]],
    vmin: float,
    vmax: float,
) -> Array1D[np.floating[Any]]:
    wmin, wmax = float(np.min(w)), float(np.max(w))
    if wmax <= wmin:
        return np.full(w.shape, 0.5 * (vmin + vmax), dtype=w.dtype)

    return vmin + (vmax - vmin) * (w - wmin) / (wmax - wmin)


def write_nx_from_adjacency(
    filename: PathLike,
    mat: Array2D[np.floating[Any]],
    *,
    layout: NetworkXLayout = NetworkXLayout.ARF,
    weighted: bool = False,
    nodecolors: Iterable[str] | None = None,
    colormap: str = "plasma",
    vmin: float = 0.5,
    vmax: float = 5.0,
    overwrite: bool = False,
) -> None:
    """Write a ``networkx`` graph for the given adjacency matrix *mat*.

    :arg layout: the layout used to position the nodes.
    :arg weighted: if *True*, the edges are scaled by the entries of *mat*.
    :arg nodecolors: a list of colors for each node given as hexadecimal strings,
        i.e. ``#000000`` (see :func:`to_color`).
    """
    import networkx as nx  # ty: ignore[import-not-found,unused-ignore-comment,unused-ignore-comment]

    filename = pathlib.Path(filename)
    if not overwrite and filename.exists():
        raise FileExistsError(f"output file '{filename}' already exists")

    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"'mat' must be a square matrix: {mat.shape}")

    n, _ = mat.shape
    if nodecolors is not None:
        nodecolors = tuple(nodecolors)
        if len(nodecolors) != n:
            raise ValueError(
                f"incorrect number of node colors: got {len(nodecolors)} "
                f"but expected {n}"
            )

    graph = nx.from_numpy_array(mat)
    if layout == NetworkXLayout.Circular:
        layout = nx.circular_layout(graph)
    elif layout == NetworkXLayout.ARF:
        layout = nx.arf_layout(graph)
    elif layout == NetworkXLayout.Bipartite:
        layout = nx.bipartite_layout(graph)
    elif layout == NetworkXLayout.BFS:
        layout = nx.bfs_layout(graph, graph.node(0))
    elif layout == NetworkXLayout.ForceAtlas2:
        layout = nx.forceatlas2_layout(graph)
    elif layout == NetworkXLayout.KamadaKawai:
        layout = nx.kamada_kawai_layout(graph)
    elif layout == NetworkXLayout.Planar:
        layout = nx.planar_layout(graph)
    elif layout == NetworkXLayout.Shell:
        layout = nx.shell_layout(graph)
    elif layout == NetworkXLayout.Spring:
        layout = nx.spring_layout(graph, iterations=1024)
    elif layout == NetworkXLayout.Spectral:
        layout = nx.spectral_layout(graph)
    elif layout == NetworkXLayout.Spiral:
        layout = nx.spiral_layout(graph)
    elif layout == NetworkXLayout.Multipartite:
        layout = nx.multipartite_layout(graph)
    else:
        raise ValueError(f"unsupported layout: {layout}")

    with figure(filename) as fig:
        ax = fig.gca()

        nx.draw_networkx_nodes(
            graph,
            layout,
            ax=ax,
            node_color=nodecolors,
        )
        nx.draw_networkx_labels(graph, layout, ax=ax)

        widths = None
        edgecolors = None
        if weighted and graph.number_of_edges() > 0:
            edges = list(graph.edges(data=True))

            w = np.array([data.get("weight", 1.0) for *_, data in edges])
            wmin, wmax = _weight_limits(w)
            widths = _scale_weight(w, vmin, vmax)
            edgecolors = to_color(w, colormap=colormap, vmin=wmin, vmax=wmax)

        nx.draw_networkx_edges(
            graph,
            layout,
            ax=ax,
            arrows=True,
            connectionstyle="arc3,rad=0.1",
            width=widths,
            edge_color=edgecolors,
        )

        if widths is not None:
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import Normalize

            sm = ScalarMappable(norm=Normalize(vmin=wmin, vmax=wmax), cmap=colormap)
            fig.colorbar(sm, ax=ax)

        ax.set_axis_off()


# }}}


# {{{ write_dot_from_adjacency


@enum.unique
class DotLayout(enum.Enum):
    """A list of `layout engines <https://graphviz.org/docs/layouts/>`__."""

    Neato = enum.auto()
    """Spring-type layout engine."""
    Dot = enum.auto()
    """Hierarchical or layered drawings of directed graphs."""
    FDP = enum.auto()
    """Force-Directed Placement layout engine."""
    SFDP = enum.auto()
    """A scalable FDP layout engine."""
    Circo = enum.auto()
    """A circular layout engine."""
    TwoPi = enum.auto()
    """A radial layout engine."""
    Osage = enum.auto()
    """An engine for clustered graphs."""
    Patchwork = enum.auto()
    """Draws map of clustered graph using a squarified treemap layout."""


def write_dot_from_adjacency(
    filename: PathLike,
    mat: Array2D[np.floating[Any]],
    *,
    nodenames: Iterable[str] | None = None,
    nodecolors: Iterable[str] | None = None,
    layout: DotLayout = DotLayout.Neato,
    weighted: bool = False,
    colormap: str = "plasma",
    vmin: float = 1.0,
    vmax: float = 10.0,
    overwrite: bool = False,
) -> None:
    """Write a `*.dot* <https://graphviz.org/doc/info/lang.html>`__ file for the
    given adjacency matrix *mat*.

    :arg nodenames: a list of labels used for the nodes. Defaults to using
        the node index.
    :arg nodecolor: a list of colors for each node given as hexadeximal strings,
        i.e. ``#000000``. An alpha component can also be included.
    :arg layout: the layout used by dot to render the graph.
    :arg weighted: if *True*, the edges are scaled by the entries of *mat*.
    """
    filename = pathlib.Path(filename)
    if not overwrite and filename.exists():
        raise FileExistsError(f"output file '{filename}' already exists")

    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"'mat' must be a square matrix: {mat.shape}")

    n, _ = mat.shape
    if nodenames is None:
        nodenames = tuple(f"{i}" for i in range(n))
    else:
        nodenames = tuple(nodenames)

    if len(nodenames) != n:
        raise ValueError(
            f"incorrect number of node names: got {len(nodenames)} but expected {n}"
        )

    if nodecolors is None:  # ruff:ignore[if-else-assignment-to-same-variable]
        nodecolors = ("#000000",) * n
    else:
        nodecolors = tuple(nodecolors)

    if len(nodecolors) != n:
        raise ValueError(
            f"incorrect number of node colors: got {len(nodecolors)} but expected {n}"
        )

    with open(filename, "w", encoding="utf-8") as outf:
        outf.write("graph G {\n")
        outf.write(f"    layout={layout.name.lower()};\n")
        outf.write("    overlap=false;\n")
        outf.write('    sep="+0.5";\n')
        outf.write("\n")
        outf.write("    node [penwidth=2, shape=circle, width=1.0];\n")
        outf.write('    edge [penwidth=10, color="#6782A7C0"];\n')
        outf.write("\n")

        for i, (name, color) in enumerate(zip(nodenames, nodecolors, strict=True)):
            rgba = color
            if len(rgba) == 7:
                rgba = f"{color}C0"
            assert len(rgba) == 9

            outf.write(
                f'    "{i}" [label="{name}", style=filled, fillcolor="{rgba}"];\n'
            )

        outf.write("\n")

        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if mat[i, j] != 0]

        widths = None
        edgecolors = None
        if weighted and edges:
            w = np.array([mat[i, j] for i, j in edges])
            wmin, wmax = _weight_limits(w)
            widths = _scale_weight(w, vmin, vmax)
            edgecolors = to_color(w, colormap=colormap, vmin=wmin, vmax=wmax)

        for k, (i, j) in enumerate(edges):
            if widths is None or edgecolors is None:
                outf.write(f'    "{i}" -- "{j}";\n')
            else:
                outf.write(
                    f'    "{i}" -- "{j}" '
                    f'[penwidth={widths[k]:.2f}, color="{edgecolors[k]}"];\n'
                )

        outf.write("}\n")

    log.info("Saving '%s'", filename)


# }}}


# {{{ write_gexf_from_adjacency


def write_gexf_from_adjacency(
    filename: PathLike,
    mat: Array2D[np.floating[Any]],
    *,
    directed: bool = False,
    nodenames: Iterable[str] | None = None,
    nodecolors: Iterable[str] | None = None,
    weighted: bool = False,
    colormap: str = "plasma",
    vmin: float = 1.0,
    vmax: float = 8.0,
    overwrite: bool = False,
) -> None:
    """Write a `*.gexf* <https://gexf.net/>`__ file for the give adjacency
    matrix *mat*.

    :arg nodenames: a list of labels used for the nodes. Defaults to using
        the node index.
    :arg weighted: if *True*, the edges are scaled by the entries of *mat*.
    """
    filename = pathlib.Path(filename)
    if not overwrite and filename.exists():
        raise FileExistsError(f"output file '{filename}' already exists")

    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"'mat' must be a square matrix: {mat.shape}")

    n, _ = mat.shape
    if nodenames is None:
        nodenames = tuple(f"{i}" for i in range(n))
    else:
        nodenames = tuple(nodenames)

    if nodecolors is None:  # ruff:ignore[if-else-assignment-to-same-variable]
        nodecolors = ("#000000",) * n
    else:
        nodecolors = tuple(nodecolors)

    edgedefault = "direct" if directed else "undirected"

    from xml.etree.ElementTree import (  # ruff:ignore[suspicious-xml-etree-import]
        Element,
        ElementTree,
        SubElement,
        indent,
        register_namespace,
    )

    viz = "http://www.gexf.net/1.3/viz"
    register_namespace("viz", viz)

    # https://gexf.net/
    gexf = Element(
        "gexf",
        xmlns="http://www.gexf.net/1.3",
        version="1.3",
    )

    # {{{ metadata

    from datetime import datetime

    meta = SubElement(
        gexf,
        "meta",
        lastmodifieddate=datetime.now().strftime("%Y-%m-%d"),
    )
    creator = SubElement(meta, "creator")
    creator.text = "orbitkit"
    description = SubElement(meta, "description")
    description.text = f"{edgedefault} graph with {n} vertices"

    # }}}

    # {{{ graph

    from itertools import product

    graph = SubElement(
        gexf,
        "graph",
        mode="static",
        defaultedgetype=edgedefault,
    )

    nodes = SubElement(graph, "nodes")
    for i in range(n):
        node = SubElement(nodes, "node", id=str(i), label=nodenames[i])

        color = nodecolors[i][1:]
        r, g, b = (int(color[i : i + 2], 16) for i in (0, 2, 4))
        SubElement(node, f"{{{viz}}}color", r=str(r), g=str(g), b=str(b))

    if directed:
        edges = [(i, j) for i, j in product(range(n), range(n)) if mat[i, j] != 0]
    else:
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if mat[i, j] != 0]

    widths = None
    edgecolors = None
    if weighted and edges:
        w = np.array([mat[i, j] for i, j in edges])
        wmin, wmax = _weight_limits(w)
        widths = _scale_weight(w, vmin, vmax)
        edgecolors = to_color(w, colormap=colormap, vmin=wmin, vmax=wmax)

    edge_elems = SubElement(graph, "edges")
    for k, (i, j) in enumerate(edges):
        edge = SubElement(
            edge_elems,
            "edge",
            edge_id=str(k),
            source=str(i),
            target=str(j),
            weight=f"{mat[i, j]:g}",
        )

        if widths is not None and edgecolors is not None:
            SubElement(edge, f"{{{viz}}}size", value=f"{widths[k]:.3f}")

            color = edgecolors[k][1:]
            r, g, b = (int(color[m : m + 2], 16) for m in (0, 2, 4))
            SubElement(edge, f"{{{viz}}}color", r=str(r), g=str(g), b=str(b), a="0.8")

    # }}}

    tree = ElementTree(gexf)
    indent(tree, space="  ", level=0)
    tree.write(filename, encoding="utf-8", xml_declaration=True)

    log.info("Saving '%s'", filename)


# }}}


# {{{ write_graph_with_positions


def write_graph_with_positions(
    ax: mp.Axes,
    points: Array2D[np.floating[Any]],
    mat: Array2D[np.floating[Any]],
    *,
    nodecolor: str = "steelblue",
    edgecolor: str = "black",
    nodesize: float = 80.0,
    alpha: float = 0.75,
    linewidth: float = 1.0,
) -> None:
    _, dim = points.shape
    if dim != 2:
        raise ValueError(f"unsupported dimension: {dim}")

    # edges
    ii, jj = np.where(np.triu(mat, k=1) > 0)
    for i, j in zip(ii, jj, strict=True):
        seg = points[[i, j]]
        ax.plot(seg[:, 0], seg[:, 1], color=edgecolor, lw=linewidth, alpha=alpha)

    # nodes
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=nodesize,
        c=nodecolor,
        edgecolor=edgecolor,
        zorder=3,
    )


# }}}

import warnings

import numpy as np
from scipy.ndimage import map_coordinates
from astropy.utils.exceptions import AstropyUserWarning
from photutils.centroids import (
    centroid_2dg,
    centroid_com,
    centroid_quadratic,
    centroid_sources,
)

from prose import Block


__all__ = [
    "AdaptiveCentroid",
    "CentroidCOM",
    "CentroidGaussian2D",
    "CentroidQuadratic",
    "CentroidBallet",
]


_METHODS = ("quadratic", "com")
_RING_SIGMA = 3.0
_MAD_TO_SIGMA = 1.4826


def _odd_ceil(value):
    value = int(np.ceil(value))
    return value if value % 2 else value + 1


def centroid_com_local_sky(data, mask=None):
    """Center of mass above the median of the box border.

    A sky pedestal pulls a plain center of mass toward the box center, i.e.
    toward the starting position (#106); subtracting the border level and
    clipping negative residuals removes that pull.
    """
    data = np.asarray(data, dtype=float)
    if mask is not None:
        data = np.where(mask, np.nan, data)
    border = np.concatenate([data[0], data[-1], data[1:-1, 0], data[1:-1, -1]])
    sky = np.nanmedian(border) if np.any(np.isfinite(border)) else 0.0
    above = np.clip(np.nan_to_num(data - sky, nan=0.0), 0.0, None)
    if not np.any(above > 0):
        return np.nan, np.nan
    return centroid_com(above)


def _border_noise(data, centers, cutout):
    """Robust (MAD) noise of the border of a ``cutout`` box around each center."""
    half = cutout // 2
    noise = np.zeros(len(centers))
    for i, (x, y) in enumerate(np.rint(centers).astype(int)):
        box = data[max(y - half, 0) : y + half + 1, max(x - half, 0) : x + half + 1]
        if box.size == 0:
            continue
        border = np.concatenate([box[0], box[-1], box[1:-1, 0], box[1:-1, -1]])
        border = border[np.isfinite(border)]
        if border.size:
            noise[i] = _MAD_TO_SIGMA * np.median(np.abs(border - np.median(border)))
    return noise


class AdaptiveCentroid(Block):
    """Refine centroids using a PSF-shape-aware production policy.

    Each source is centroided with Photutils' quadratic fit or with a
    center of mass above the local sky (:func:`centroid_com_local_sky`).
    COM is used when the frame is broad (FWHM at least ``defocus_fraction``
    of ``compact_cutout``) or when the quadratic and COM centers of the
    source disagree by more than ``max(min_disagree, disagree_fwhm * FWHM)``
    and the source has a rim brighter than its center by more than three
    times the local background noise:
    a quadratic fit locks onto the brightest part of a ring-shaped defocused
    star, whose per-frame FWHM can be far below its size (#106). Otherwise
    the quadratic fit is used, with COM as a fallback when it is invalid or
    moves too far.

    ``source_methods`` fixes the method of each source for a whole run (see
    :meth:`choose_methods`), so the aperture center does not alternate
    between estimators from frame to frame. When its length differs from the
    frame's source count, the per-frame decision is used instead.

    Parameters
    ----------
    compact_cutout : int, optional
        Minimum centroid box size, by default 21 pixels.
    defocus_fraction : float, optional
        Use center-of-mass when FWHM reaches this fraction of
        ``compact_cutout``, by default 0.75.
    cutout_fwhm : float, optional
        Adaptive box size in FWHM units, by default 2.5.
    max_cutout : int, optional
        Upper bound on the adaptive box size, by default 101 pixels.
    shift_fwhm : float, optional
        Maximum accepted displacement in FWHM units, by default 0.25.
    min_shift : float, optional
        Minimum maximum displacement, by default 3 pixels.
    disagree_fwhm : float, optional
        Quadratic-COM disagreement, in FWHM units, above which a source uses
        COM, by default 0.15.
    min_disagree : float, optional
        Lower bound on that disagreement, by default 1 pixel, so neighbours
        biasing COM in a crowded box do not switch compact stars.
    source_methods : sequence of {"quadratic", "com"}, optional
        Method of each source, fixed for the run. ``None`` decides per frame.
    """

    def __init__(
        self,
        compact_cutout=21,
        defocus_fraction=0.75,
        cutout_fwhm=2.5,
        max_cutout=101,
        shift_fwhm=0.25,
        min_shift=3.0,
        disagree_fwhm=0.15,
        min_disagree=1.0,
        source_methods=None,
        name=None,
    ):
        super().__init__(name=name, read=["sources", "data", "fwhm"])
        self.compact_cutout = _odd_ceil(compact_cutout)
        self.defocus_fraction = defocus_fraction
        self.cutout_fwhm = cutout_fwhm
        self.max_cutout = _odd_ceil(max_cutout)
        self.shift_fwhm = shift_fwhm
        self.min_shift = min_shift
        self.disagree_fwhm = disagree_fwhm
        self.min_disagree = min_disagree
        if source_methods is not None:
            source_methods = np.asarray(source_methods, dtype="<U9")
            unknown = sorted(set(source_methods) - set(_METHODS))
            if unknown:
                raise ValueError(
                    f"source_methods must be 'quadratic' or 'com', got {unknown}"
                )
        self.source_methods = source_methods

    @staticmethod
    def _measure(data, coords, cutout, centroid_func):
        if not len(coords):
            return coords.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AstropyUserWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.asarray(
                centroid_sources(
                    data,
                    coords[:, 0],
                    coords[:, 1],
                    box_size=cutout,
                    centroid_func=centroid_func,
                )
            ).T

    def _geometry(self, image):
        """``(fwhm, cutout, max_shift, defocused)`` of a frame."""
        fwhm = float(image.fwhm)
        if not np.isfinite(fwhm) or fwhm <= 0:
            fwhm = self.compact_cutout / 3
        cutout = min(
            self.max_cutout,
            _odd_ceil(max(self.compact_cutout, self.cutout_fwhm * fwhm)),
        )
        max_shift = max(self.min_shift, self.shift_fwhm * fwhm)
        defocused = fwhm >= self.defocus_fraction * self.compact_cutout
        return fwhm, cutout, max_shift, defocused

    def _candidates(self, image, coords, cutout):
        """Quadratic and local-sky COM centers of ``coords``."""
        quad = self._measure(image.data, coords, cutout, centroid_quadratic)
        com = self._measure(image.data, coords, cutout, centroid_com_local_sky)
        return quad, com

    def _prefer_com(self, data, quad, com, fwhm, cutout):
        """Require a central depression before treating disagreement as a ring."""
        limit = max(self.min_disagree, self.disagree_fwhm * fwhm)
        com_ok = np.all(np.isfinite(com), axis=1)
        quad_ok = np.all(np.isfinite(quad), axis=1)
        prefer_com = com_ok & ~quad_ok
        distance = np.linalg.norm(quad - com, axis=1)
        candidates = com_ok & quad_ok & (distance > limit)
        if candidates.any():
            # Sample around the COM at the radius of the fitted peak. A
            # compact companion can pull the COM but brightens only one sector.
            angles = np.arange(16) * (2 * np.pi / 16)
            directions = np.column_stack((np.cos(angles), np.sin(angles)))
            centers = com[candidates]
            rim = centers[:, None, :] + distance[candidates, None, None] * directions

            def sample(xy):
                return map_coordinates(
                    data,
                    [xy[..., 1], xy[..., 0]],
                    order=1,
                    mode="nearest",
                    output=float,
                )

            contrast = np.median(sample(rim), axis=1) - sample(centers)
            margin = _RING_SIGMA * _border_noise(data, centers, cutout)
            prefer_com[candidates] = contrast > margin
        return prefer_com

    def choose_methods(self, image, *, for_vote=False):
        """Classify aligned sources as quadratic or COM for the run.

        Broad frames default to COM. With ``for_vote=True``, a broad PSF
        without ring evidence returns ``"broad"`` so sharper observations
        can decide. Off-detector positions return ``"unseen"``. Return
        ``None`` without pixels or geometry.
        """
        if getattr(image, "data", None) is None:
            return None
        try:
            coords = np.asarray(image.sources.coords, dtype=float)
            fwhm, cutout, _, defocused = self._geometry(image)
        except (AttributeError, TypeError, ValueError):
            return None
        inside = np.all(
            (coords > 0) & (coords < np.asarray(image.data.shape[::-1]) - 1), axis=1
        )
        methods = np.full(len(coords), "unseen", dtype="<U9")
        if defocused and not for_vote:
            methods[inside] = "com"
            return methods
        quad, com = self._candidates(image, coords[inside], cutout)
        prefer_com = self._prefer_com(image.data, quad, com, fwhm, cutout)
        if defocused:
            # A failed quadratic fit on a broad blend is not evidence of a ring.
            prefer_com &= np.all(np.isfinite(quad), axis=1)
        methods[inside] = np.where(
            prefer_com,
            "com",
            "broad" if defocused else "quadratic",
        )
        return methods

    def _primary_is_com(self, data, n, quad, com, fwhm, cutout, defocused, in_image):
        if self.source_methods is not None and len(self.source_methods) == n:
            return self.source_methods[in_image] == "com"
        if defocused:
            return np.ones(len(quad), dtype=bool)
        return self._prefer_com(data, quad, com, fwhm, cutout)

    def run(self, image):
        original = image.sources.coords.copy()
        fwhm, cutout, max_shift, defocused = self._geometry(image)

        in_image = np.all(original < image.shape[::-1] - (1, 1), axis=1)
        in_image &= np.all(original > (0, 0), axis=1)
        final = original.copy()
        methods = np.full(len(original), "region", dtype="<U9")
        valid = np.zeros(len(original), dtype=bool)

        indices = np.flatnonzero(in_image)
        start = original[in_image]
        quad, com = self._candidates(image, start, cutout)
        primary_com = self._primary_is_com(
            image.data, len(original), quad, com, fwhm, cutout, defocused, in_image
        )

        def _ok(candidates):
            shifts = np.linalg.norm(candidates - start, axis=1)
            with np.errstate(invalid="ignore"):
                return np.all(np.isfinite(candidates), axis=1) & (shifts < max_shift)

        quad_ok, com_ok = _ok(quad), _ok(com)
        # A brighter neighbour can win the quadratic peak search in a wide
        # box. Search near the aligned source before falling back to COM.
        retry = ~primary_com & ~quad_ok & np.all(np.isfinite(quad), axis=1)
        if np.any(retry):
            local_box = max(5, 2 * int(np.ceil(max_shift)) + 1)
            quad[retry] = self._measure(
                image.data, start[retry], min(cutout, local_box), centroid_quadratic
            )
            quad_ok = _ok(quad)
        use_quad = ~primary_com & quad_ok
        # COM is the source's method, or the fallback when a quadratic fit is
        # invalid or jumps too far.
        use_com = ~use_quad & com_ok
        final[indices[use_quad]] = quad[use_quad]
        final[indices[use_com]] = com[use_com]
        methods[indices[use_quad]] = "quadratic"
        methods[indices[use_com]] = "com"
        valid[indices[use_quad | use_com]] = True

        image.sources.coords = final
        image.centroid_methods = methods
        image.centroid_shifts = np.linalg.norm(final - original, axis=1)
        image.centroid_valid = valid
        image.centroid_cutout = cutout
        image.centroid_max_shift = max_shift

    @property
    def citations(self) -> list:
        return super().citations + ["photutils"]


class _PhotutilsCentroid(Block):
    def __init__(self, centroid_func, limit=None, cutout=21, name=None):
        """Photutils centroiding

        Parameters
        ----------
        centroid_func : function
            photutils.centroids function
        limit : int, optional
            maximum deviation from initial coordinate, by default `cutout/2`
        cutout : int, optional
            size of the cutout to be used for centroiding, by default 21
        """
        super().__init__(name=name, read=["sources", "data"])
        self.cutout = cutout
        self.centroid_func = centroid_func
        if limit is None:
            limit = cutout / 2
        self.limit = limit

    def run(self, image):
        # *%+#@ photutils check (see photutils.centroids.core code...)
        """
        Run centroiding on the given image.

        Parameters
        ----------
        image : prose.Image
            the image to be processed

        Notes
        -----
        The centroiding is done on the detected sources and the new positions are
        stored in the `sources` attribute of the image. The sources that are
        outside the image are ignored.

        The `limit` parameter is used to set the maximum deviation from the
        initial coordinate. If the deviation is larger than `limit`, the source
        is kept at its original position.

        """
        in_image = np.all(image.sources.coords < image.shape[::-1] - (1, 1), axis=1)
        in_image = np.logical_and(
            in_image, np.all(image.sources.coords > (0, 0), axis=1)
        )
        x, y = image.sources.coords[in_image].T.copy()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AstropyUserWarning)
            centroid_sources_coords = np.array(
                centroid_sources(
                    image.data,
                    x,
                    y,
                    box_size=self.cutout,
                    centroid_func=self.centroid_func,
                )
            ).T

        sources_coords = image.sources.coords.copy()
        sources_coords[in_image] = centroid_sources_coords
        in_limit = (
            np.linalg.norm(image.sources.coords - sources_coords, axis=1) < self.limit
        )
        final_sources_coords = image.sources.coords.copy()
        final_sources_coords[in_limit] = sources_coords[in_limit]
        image.sources.coords = final_sources_coords

    @property
    def citations(self) -> list:
        return super().citations + ["photutils"]


class CentroidCOM(_PhotutilsCentroid):
    """Centroiding using ``photutils.centroids.centroid_com``

    |read| ``Image.sources``

    |write| ``Image.sources``

    Parameters
    ----------
    limit : int, optional
        maximum deviation from initial coordinate, by default `cutout/2`
    cutout : int, optional
        size of the cutout to be used for centroiding, by default 21
    """

    def __init__(self, limit=None, cutout=21):
        super().__init__(centroid_func=centroid_com, limit=limit, cutout=cutout)


class CentroidGaussian2D(_PhotutilsCentroid):
    """Centroiding using ``photutils.centroids.centroid_2dg``

    |read| ``Image.sources``

    |write| ``Image.sources``

    Parameters
    ----------
    limit : int, optional
        maximum deviation from initial coordinate, by default `cutout/2`
    cutout : int, optional
        size of the cutout to be used for centroiding, by default 21
    """

    def __init__(self, limit=None, cutout=21):
        super().__init__(centroid_func=centroid_2dg, limit=limit, cutout=cutout)


class CentroidQuadratic(_PhotutilsCentroid):
    """Centroiding using ``photutils.centroids.centroid_quadratic``

    |read| ``Image.sources``

    |write| ``Image.sources``

    Parameters
    ----------
    limit : int, optional
        maximum deviation from initial coordinate, by default `cutout/2`
    cutout : int, optional
        size of the cutout to be used for centroiding, by default 21
    """

    def __init__(self, limit=None, cutout=21):
        super().__init__(centroid_func=centroid_quadratic, limit=limit, cutout=cutout)


class CentroidBallet(Block):
    """Centroid sources with the pretrained JAX/Flax Ballet CNN.

    Parameters
    ----------
    model_file : path-like, optional
        Eloy-compatible ``centroid_15x15.npz`` weights. When omitted, weights
        are downloaded from ``lgrcia/ballet`` on Hugging Face Hub.
    model : object, optional
        An initialized object exposing ``centroid(cutouts)``. Primarily useful
        for sharing a model between blocks or for testing.
    limit : float, optional
        Maximum accepted displacement in pixels, by default 7.5.
    """

    def __init__(self, model_file=None, model=None, limit=None, name=None):
        super().__init__(name=name, read=["sources", "data"])
        if model is not None and model_file is not None:
            raise ValueError("pass either model or model_file, not both")
        if model is None:
            from prose.ballet import Ballet

            model = Ballet(model_file=model_file)
        self.model = model
        self.cutout = 15
        self.limit = self.cutout / 2 if limit is None else limit

    def run(self, image):
        n = self.cutout
        in_image = np.all(image.sources.coords < image.shape[::-1] - (1, 1), axis=1)
        in_image = np.logical_and(
            in_image, np.all(image.sources.coords > (0, 0), axis=1)
        )
        in_image_coords = image.sources.coords[in_image].copy()
        cutouts = image.data_cutouts(in_image_coords, (n, n))
        cutouts_origins = in_image_coords - n / 2

        centroid_sources_coords = cutouts_origins + self.model.centroid(cutouts)
        # if coords is nan (any of x, y), keep old coord
        nan_mask = np.any(np.isnan(centroid_sources_coords), 1)
        centroid_sources_coords[nan_mask] = in_image_coords[nan_mask]

        # apply limit
        sources_coords = image.sources.coords.copy()
        sources_coords[in_image] = centroid_sources_coords
        in_limit = (
            np.linalg.norm(image.sources.coords - sources_coords, axis=1) < self.limit
        )
        final_sources_coords = image.sources.coords.copy()
        final_sources_coords[in_limit] = sources_coords[in_limit]
        image.sources.coords = final_sources_coords

    @property
    def citations(self):
        return super().citations + ["jax", "flax", "ballet"]

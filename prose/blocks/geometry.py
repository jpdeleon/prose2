import logging
from copy import deepcopy
from types import SimpleNamespace
from typing import Optional, Union

import numpy as np
from scipy.spatial import cKDTree
from skimage.transform import AffineTransform
from twirl import quads
from twirl.geometry import get_transform_matrix, pad
from twirl.match import count_cross_match

from prose.core import Block, Image
from prose.utils import cross_match

__all__ = [
    "Trim",
    "Cutouts",
    "Drizzle",
    "ComputeTransformXYShift",
    "ComputeTransformTwirl",
]

logger = logging.getLogger(__name__)

# Translation-only fallback (sparse fields without celestial WCS). A shift is
# accepted only when this many reference stars land on frame stars: two points
# over-determine a 2-parameter translation, so the match checks itself.
MIN_TRANSLATION_MATCHES = 2
# Same pixel tolerance as the twirl solve and its refinement.
TRANSLATION_TOLERANCE = 2.0
# Brightest frame detections tried as offset candidates; bounds the cost on
# rich frames, where this fallback only runs after twirl has failed.
MAX_TRANSLATION_CANDIDATES = 50


def _matched_pairs(points: np.ndarray, tree: cKDTree, tolerance: float) -> frozenset:
    """``(point index, tree index)`` pairs within *tolerance*, one per tree point."""
    dist, idx = tree.query(points, distance_upper_bound=tolerance)
    matched = np.flatnonzero(np.isfinite(dist))
    _, first = np.unique(idx[matched], return_index=True)
    return frozenset(zip(matched[first].tolist(), idx[matched][first].tolist()))


def transform_agrees_with_stars(
    transform: AffineTransform,
    ref_coords: np.ndarray,
    image_coords: np.ndarray,
    tolerance: float = TRANSLATION_TOLERANCE,
    min_matches: int = MIN_TRANSLATION_MATCHES,
) -> bool:
    """Whether *transform* (frame to reference pixels) puts the frame's stars on
    reference stars.

    A frame with fewer than ``min_matches`` detections, or a reference with fewer
    stars, cannot contradict the transform, so it is accepted unchecked.
    """
    ref = np.asarray(ref_coords, dtype=float).reshape(-1, 2)
    img = np.asarray(image_coords, dtype=float).reshape(-1, 2)
    if len(ref) < min_matches or len(img) < min_matches:
        return True
    moved = transform(img)
    return len(_matched_pairs(moved, cKDTree(ref), tolerance)) >= min_matches


def match_translation(
    ref_coords: np.ndarray,
    image_coords: np.ndarray,
    tolerance: float = TRANSLATION_TOLERANCE,
    min_matches: int = MIN_TRANSLATION_MATCHES,
) -> Optional[np.ndarray]:
    """Shift mapping frame pixels onto reference pixels, or ``None``.

    Every reference/frame pair proposes an offset; an offset scores the number of
    reference stars that then land within ``tolerance`` of a distinct frame star.
    The best-scoring set of matched pairs must have at least ``min_matches``
    stars and be unique: if two different sets tie, the shift is ambiguous and
    no shift is returned. The result is the mean offset of the matched pairs.

    Unlike :meth:`ComputeTransformXYShift.xyshift`, this never returns a
    zero shift for frames that do not match.
    """
    ref = np.asarray(ref_coords, dtype=float).reshape(-1, 2)
    img = np.asarray(image_coords, dtype=float).reshape(-1, 2)
    img = img[:MAX_TRANSLATION_CANDIDATES]
    if len(ref) < min_matches or len(img) < min_matches:
        return None

    tree = cKDTree(img)
    best_count, best_pairs = 0, set()
    for offset in (img[None, :, :] - ref[:, None, :]).reshape(-1, 2):
        pairs = _matched_pairs(ref + offset, tree, tolerance)
        if len(pairs) > best_count:
            best_count, best_pairs = len(pairs), {pairs}
        elif len(pairs) == best_count:
            best_pairs.add(pairs)

    if best_count < min_matches or len(best_pairs) != 1:
        return None
    ref_idx, img_idx = map(list, zip(*sorted(next(iter(best_pairs)))))
    return (ref[ref_idx] - img[img_idx]).mean(axis=0)


class Trim(Block):
    """Image trimming

    If trim is not specified, triming is taken from the "overscan" in image metadata

    |write| ``Image.header``

    |modify|

    Parameters
    ----------
    skip_wcs : bool, optional
        whether to skip applying trim to WCS (If None: wcs is skipped only
        if image is not plated solved), by default None
    trim : tuple, int or flot, optional
        (x, y) trim values, by default None which uses the ``trim`` value
        from the image telescope definition. If an int or a float is provided trim will be be applied to both axes.

    """

    def __init__(self, trim=None, skip_wcs=None, name=None, verbose=False):
        super().__init__(name, verbose)
        assert (skip_wcs is None) or isinstance(
            skip_wcs, bool
        ), "skip_wcs must be None or bool"
        self.skip_wcs = skip_wcs
        if isinstance(trim, (int, float)):
            trim = (trim, trim)
        self.trim = trim
        self._parallel_friendly = True

    def run(self, image):
        """
        Trim the image

        Parameters
        ----------
        image : Image
            Image to be trimmed

        Notes
        -----
        If trim is not specified, triming is taken from the "overscan" in image metadata
        """
        trim = self.trim if self.trim is not None else image.metadata["overscan"]
        center = image.shape[::-1] / 2
        shape = image.shape - 2 * np.array(trim)
        if self.skip_wcs is None:
            skip_wcs = not image.plate_solved
        else:
            skip_wcs = self.skip_wcs
        cutout = image.cutout(center, shape, wcs=skip_wcs)
        image.data = cutout.data
        image.sources = cutout.sources
        image.wcs = cutout.wcs


class Cutouts(Block):
    def __init__(
        self,
        shape: Union[int, tuple] = 50,
        wcs: bool = False,
        name: Optional[str] = None,
        sources: bool = False,
    ):
        """Create cutouts around all sources

        |read| :code:`Image.sources`

        |write| :code:`Image.cutouts`

        Parameters
        ----------
        shape : int or tuple, optional
            cutout shape, by default 50
        wcs : bool, optional
            whether to compute cutouts WCS, by default False
        name : str, optional
            name of the blocks, by default None
        sources: bool, optional
            whether to keep sources in cutouts, by default False
        """
        super().__init__(name=name, read=["sources"])
        if isinstance(shape, int):
            shape = (shape, shape)
        self.shape = shape
        self.wcs = wcs
        self.sources = sources
        self._parallel_friendly = True

    def run(self, image: Image):
        """Create cutouts around all sources

        Parameters
        ----------
        image : Image
            input image

        Notes
        -----
        All cutouts are created with the same shape, centered on each source.
        The cutouts are stored in the `image.cutouts` attribute.
        """
        cutouts = [
            image.cutout(coords, self.shape, wcs=self.wcs, sources=self.sources)
            for coords in image.sources.coords
        ]
        # Older images can carry an instance attribute shadowing the computed map.
        image.__dict__.pop("cutouts", None)
        image.set("cutouts", cutouts)


# TODO: delete?
class _SetAffineTransform(Block):
    def __init__(self, name=None, verbose=False):
        super().__init__(name, verbose)
        self._parallel_friendly = True

    def run(self, image):
        rotation = image.__dict__.get("rotation", 0)
        translation = image.__dict__.get("translation", (0, 0))
        scale = image.__dict__.get("scale", 0)
        image.transform = AffineTransform(
            rotation=rotation, translation=translation, scale=scale
        )

    @property
    def citations(self):
        return super().citations + ["scikit-image"]


class Drizzle(Block):
    def __init__(self, reference, pixfrac=1.0, **kwargs):
        """Produce a dithered image. Requires :code:`drizzle` package.

        All images (including reference must be plate-solved). After :code:`terminate` is called
        (e.g. when a sequence is entirely ran), the dithered image can be found in self.image

        Parameters
        ----------
        reference : prose.Image
            Reference image on which the stacking is based
        pixfrac : float, optional
            fraction of pixel used in dithering, by default 1.
        """
        from drizzle import drizzle

        super().__init__(self, **kwargs)
        self.pixfrac = pixfrac
        reference.wcs.pixel_shape = reference.shape
        self.drizzle = drizzle.Drizzle(outwcs=reference.wcs, pixfrac=pixfrac)
        self.image = reference.copy()

    def run(self, image):
        self.drizzle.add_image(image.data, image.wcs)

    def terminate(self):
        self.image.data = self.drizzle.outsci


class ComputeTransformTwirl(Block):
    """
    Compute transformation of an image to a reference image

    |read| :code:`Image.sources` on both reference and input image

    |write| :code:`Image.transform`

    Three strategies are tried in order, and the frame is discarded if all fail:

    1. twirl quad matching (needs four reference stars and five detections);
    2. the celestial WCS of both images, unless the detected stars contradict
       it (:func:`transform_agrees_with_stars`). MuSCAT/MuSCAT2 calibration
       copies one WCS into every frame of a band, which is stale once the
       pointing drifts;
    3. a translation that at least two stars agree on (:func:`match_translation`),
       for sparse fields without celestial WCS. It cannot express rotation or
       scale, which is adequate for equatorially tracked frames of one night.

    Parameters
    ----------
    ref : Image
        Image containing detected sources
    n : int, optional
        Number of stars to consider to compute transformation, by default 10

    Raises
    ------
    SingularMatrix
        Transformation matrix could not be computed. Check the sources in both the reference and input image.
    """

    def __init__(self, reference_image: Image, n=10, rtol=0.02, **kwargs):
        super().__init__(**kwargs)
        # Solving needs reference coordinates and WCS, not reference pixels.
        # Keep a private lightweight Image rather than serializing a full CCD.
        self.reference_image = SimpleNamespace(
            data=None, wcs=deepcopy(getattr(reference_image, "wcs", None))
        )
        ref_coords = reference_image.sources.coords
        self.ref = ref_coords[0:n].copy()
        self.n = n
        self._parallel_friendly = True

        # twirl
        self.rtol = rtol
        self.tree_ref = None
        self.worker_shared_arrays = (self.ref,)
        if len(self.ref) >= 4:
            self.quads_ref, self.asterisms_ref = quads.hashes(self.ref)
            self.tree_ref = cKDTree(self.quads_ref)
            self.worker_shared_arrays += (self.quads_ref, self.asterisms_ref)
        elif not getattr(self.reference_image.wcs, "has_celestial", False):
            logger.info(
                f"{len(self.ref)} alignment stars cannot form twirl quads and the "
                "reference has no celestial WCS; frames without one are aligned "
                "by translation only"
            )

    def run(self, image):
        for strategy in (
            self._twirl_transform,
            self._wcs_transform,
            self._translation_transform,
        ):
            transform = strategy(image)
            if transform is not None:
                image.transform = transform
                return
        logger.warning(
            "ComputeTransformTwirl failed to solve a transform; discarding image"
        )
        image.discard = True

    def _twirl_transform(self, image) -> Optional[AffineTransform]:
        if len(image.sources.coords) < 5:
            return None
        try:
            result = self.solve(image.sources.coords)
        except Exception:
            logger.debug("twirl solve raised", exc_info=True)
            return None
        return None if result is None else AffineTransform(result).inverse

    def _wcs_transform(self, image) -> Optional[AffineTransform]:
        ref_wcs = getattr(self.reference_image, "wcs", None)
        img_wcs = getattr(image, "wcs", None)
        if not (
            getattr(ref_wcs, "has_celestial", False)
            and getattr(img_wcs, "has_celestial", False)
        ):
            return None
        try:
            ny, nx = image.shape
            grid_x, grid_y = np.meshgrid(
                np.linspace(0, nx - 1, 3), np.linspace(0, ny - 1, 3)
            )
            dst_pts = np.column_stack([grid_x.ravel(), grid_y.ravel()])
            sky_coords = img_wcs.pixel_to_world(dst_pts[:, 0], dst_pts[:, 1])
            src_x, src_y = ref_wcs.world_to_pixel(sky_coords)
            src_pts = np.column_stack([src_x, src_y])
            t = AffineTransform()
            if not t.estimate(dst_pts, src_pts):
                return None
        except Exception:
            logger.debug("WCS transform failed", exc_info=True)
            return None
        # MuSCAT/MuSCAT2 calibration writes one WCS into every frame of a band,
        # so a WCS can be stale for a drifted frame. Use it only if the stars agree.
        if not transform_agrees_with_stars(t, self.ref, image.sources.coords):
            logger.debug("WCS transform contradicts the detected stars; ignoring it")
            return None
        return t

    def _translation_transform(self, image) -> Optional[AffineTransform]:
        shift = match_translation(self.ref, image.sources.coords)
        if shift is None:
            return None
        logger.debug(f"aligned by translation only: shift {shift}")
        return AffineTransform(translation=shift)

    def solve(self, coords, tolerance=2, refine=True):
        n_stars = min(len(coords), self.n if self.n is not None else 12, 15)
        if self.tree_ref is None or n_stars < 4:
            return None
        quads_image, asterisms_image = quads.hashes(coords[0:n_stars])
        tree_image = cKDTree(quads_image)
        min_match = 0.7

        ball_query = tree_image.query_ball_tree(self.tree_ref, r=self.rtol)
        pairs = []
        for i, j in enumerate(ball_query):
            if len(j) > 0:
                pairs += [[i, k] for k in j]

        matches = []

        for i, j in pairs:
            M = get_transform_matrix(self.asterisms_ref[j], asterisms_image[i])
            test = (M @ pad(self.ref).T)[0:2].T
            match = count_cross_match(coords, test, tolerance)
            matches.append(match)

            if min_match is not None:
                if isinstance(min_match, float):
                    if match >= min_match * len(coords):
                        break

        if len(matches) == 0:
            return None
        else:
            i, j = pairs[np.argmax(matches)]
            if refine:
                M = get_transform_matrix(self.asterisms_ref[j], asterisms_image[i])
                test = (M @ pad(self.ref).T)[0:2].T
                s1, s2 = cross_match(
                    coords, test, tolerance=tolerance, return_idxs=True
                ).T
                M = get_transform_matrix(self.ref[s2], coords[s1])
            else:
                M = get_transform_matrix(self.asterisms_ref[j], asterisms_image[i])

            return M


# backward compatibility
ComputeTransform = ComputeTransformTwirl


class ComputeTransformXYShift(Block):
    """
    Compute translational transform of a target image to a reference image

    |read| ``Image.sources`` on both reference and input image

    |write| ``Image.transform``

    Parameters
    ----------
    ref : Image
        image containing detected sources
    n : int, optional
        number of stars to consider to compute transformation, by default 10
    """

    def __init__(self, reference_image: Image, n=10, discard=True, **kwargs):
        super().__init__(**kwargs)
        ref_coords = reference_image.sources.coords
        self.n = n
        self.ref_coords = ref_coords[0:n].copy()
        self.discard = discard
        self._parallel_friendly = True

    def run(self, image):
        if len(image.sources.coords) >= 5:
            if len(image.sources.coords) <= 2:
                shift = self.ref_coords[0] - image.sources.coords[0]
            else:
                shift = self.xyshift(image.sources.coords, self.ref_coords)
            if shift is not None:
                image.transform = AffineTransform(translation=shift)
            else:
                image.discard = True
        else:
            image.discard = True

    def xyshift(self, im_stars_pos, ref_stars_pos, tolerance=1.5):
        """
        Compute shift between two set of coordinates (e.g. stars)

        Parameters
        ----------
        im_stars_pos : list or ndarray
            (x,y) coordinates of n points (shape should be (2, n))
        ref_stars_pos : list or ndarray
            [(x,y) coordinates of n points (shape should be (2, n)). Reference set
        tolerance : float, optional
            by default 1.5
        clean : bool, optional
            Merge coordinates if too close, by default False

        Returns
        -------
        ndarray
            (dx, dy) shift
        """
        assert (
            len(im_stars_pos) > 2
        ), f"{len(im_stars_pos)} star coordinates provided (should be > 2)"

        clean_ref = ref_stars_pos
        clean_im = im_stars_pos

        delta_x = np.array([clean_ref[:, 0] - v for v in clean_im[:, 0]]).flatten()
        delta_y = np.array([clean_ref[:, 1] - v for v in clean_im[:, 1]]).flatten()

        delta_x_compare = []
        for i, dxi in enumerate(delta_x):
            dcxi = dxi - delta_x
            dcxi[i] = np.inf
            delta_x_compare.append(dcxi)

        delta_y_compare = []
        for i, dyi in enumerate(delta_y):
            dcyi = dyi - delta_y
            dcyi[i] = np.inf
            delta_y_compare.append(dcyi)

        tests = [
            np.logical_and(np.abs(dxc) < tolerance, np.abs(dyc) < tolerance)
            for dxc, dyc in zip(delta_x_compare, delta_y_compare)
        ]
        num = np.array([np.count_nonzero(test) for test in tests])

        max_count_num_i = int(np.argmax(num))
        max_nums_ids = np.argwhere(num == num[max_count_num_i]).flatten()
        dxs = np.array([delta_x[np.where(tests[i])] for i in max_nums_ids])
        dys = np.array([delta_y[np.where(tests[i])] for i in max_nums_ids])

        return np.nan_to_num(np.array([np.mean(dxs), np.mean(dys)]))

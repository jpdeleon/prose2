import logging
import warnings
from typing import Optional
import numpy as np
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder
from scipy.interpolate import interp1d
from skimage.measure import label, regionprops

from prose import Block, Image
from prose.compact_detections import too_compact, validate_min_area_sigma
from prose.core.image import Buffer
from prose.console_utils import info
from prose.core.source import *

__all__ = [
    "DAOFindStars",
    "SEDetection",
    "AutoSourceDetection",
    "PointSourceDetection",
    "Peaks",
]

AXIS_RATIO_WARN_MIN = 3  # warn only when the cut removes at least this many
AXIS_RATIO_WARN_FRACTION = 0.25  # ...and more than this share of candidates
AXIS_RATIO_STRIP = 1e-3  # below this a region is a one-pixel-wide strip, not a star


def _axis_ratio(region) -> float:
    """Minor-to-major axis ratio of a region; 1.0 (round) when the major axis is 0."""
    major = region.axis_major_length
    if not major > 0:
        return 1.0
    return float(region.axis_minor_length / major)


def _validate_axis_ratio(value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"min_axis_ratio must be in [0, 1], got {value}")
    return value


class _SourceDetection(Block):
    def __init__(
        self,
        threshold: float = 4,
        n: int = None,
        sort: bool = True,
        min_separation: float = None,
        min_area: float = 0,
        minor_length: float = 0,
        min_sources: int = 0,
        name: str = None,
        min_axis_ratio: float = 0.0,
        min_area_sigma: float = 0.0,
    ):
        """Base class for sources detection.

        |read| :code:`Image.data`

        Parameters
        ----------
        threshold : float, optional
            detection threshold for sources, by default 4
        n : int, optional
            number of sources to detect, by default None
        sort : bool, optional
            whether to sort per ADU peak value (from the greatest), by default True
        min_separation : float, optional
            minimum separation in pixels from one source to the other. Between two sources, greater ADU is kept, by default None
        min_area : float, optional
            minimum area in pixels of the sources to detect, by default 0
        minor_length : float, optional
            minimum length of semi-major axis of sources to detect, by default 0
        min_sources : int, optional
            minimum number of sources to detect. If fewer are found, the image is discarded, by default 0
        name : str, optional
            name of the block, by default None
        min_axis_ratio : float, optional
            minimum minor/major axis ratio (in [0, 1]) of the thresholded region;
            rejects elongated detections such as meteor, satellite or airplane
            streaks (streaks measured b/a 0.08-0.09; real stars smeared by poor
            tracking went down to 0.20). The ratio is
            measured on the thresholded region, not the true PSF, so keep it
            low for defocused data, where a faint donut may pass threshold only
            as a partial arc. Removed regions are stored in
            ``image.computed["axis_ratio_rejected"]`` and logged at DEBUG; a
            WARNING flags cuts that remove a large share of the detections.
            By default 0 (no cut)
        min_area_sigma : float, optional
            rejects detections whose thresholded area is more than this many
            robust sigma below the frame's log(area)-log(peak) relation, such
            as cosmic-ray hits, which reach a star-like peak in a few pixels
            (see :mod:`prose.compact_detections`). Needs a compact PSF and at
            least 10 detections; leave it off for defocused data. Removed
            regions are stored in ``image.computed["compact_rejected"]``.
            By default 0 (no cut)
        """
        super().__init__(name=name, read=["data"])
        self.min_axis_ratio = _validate_axis_ratio(min_axis_ratio)
        self.min_area_sigma = validate_min_area_sigma(min_area_sigma)
        self.n = n
        self.sort = sort
        self.min_separation = min_separation
        self.threshold = threshold
        self.min_area = min_area
        self.minor_length = minor_length
        self.min_sources = min_sources

    def _run(self, buffer):
        super()._run(buffer)

        # We need the image object, which could be buffer or buffer[0]
        if isinstance(buffer, Buffer):
            image = buffer[0] if self.size == 1 else buffer
        else:
            image = buffer

        if not image.discard and self.min_sources > 0:
            if image.sources is None or len(image.sources) < self.min_sources:
                im_id = getattr(
                    image, "path", getattr(image, "filename", f"frame {image.i}")
                )
                logger = logging.getLogger("prose")
                logger.warning(
                    f"discarding {im_id}: {len(image.sources) if image.sources is not None else 0} sources < {self.min_sources}"
                )
                image.discard = True

    def clean(self, sources):
        """Clean the sources list.

        Sort the sources given a function
        If min_separation is set, remove sources that are closer than this value to the previous one
        If n is set, keep only the n brightest sources
        If min_area or minor_length is set, remove sources with lower area or semi-major axis than this value

        Parameters
        ----------
        sources : list
            list of sources to clean

        Returns
        -------
        _sources : list
            cleaned list of sources
        """
        peaks = np.array([s.peak for s in sources])
        _sources = sources.copy()

        if len(sources) > 0:
            if self.sort:
                idxs = np.argsort(peaks)[::-1]
                _sources = sources[idxs]
            if self.min_separation:
                final_sources = _sources.copy()
                # build an (N, 2) coords array that works whether final_sources
                # is a Sources collection (PointSourceDetection) or a plain
                # ndarray of source objects (AutoSourceDetection/TraceDetection)
                coords = np.array([source.coords for source in final_sources])

                for s in final_sources:
                    s.keep = True

                for i, s in enumerate(final_sources):
                    if final_sources[i].keep:
                        distances = np.linalg.norm(s.coords - coords, axis=1)
                        distances[i] = np.nan
                        idxs = np.flatnonzero(distances < self.min_separation)
                        for j in idxs[idxs > i]:
                            final_sources[int(j)].keep = False

                _sources = _sources[np.array([s.keep for s in final_sources])]

            for i, s in enumerate(_sources):
                s.i = i

            if self.n is not None:
                _sources = _sources[0 : self.n]

            return _sources

        else:
            return []

    # TODO: obsolete, redo
    def auto_threshold(self, image):
        if self.verbose:
            info("SegmentedPeaks threshold optimisation ...")
        thresholds = np.exp(np.linspace(np.log(1.5), np.log(500), 30))
        detected = [len(self._regions(image, t)) for t in thresholds]
        self.threshold = interp1d(detected, thresholds, fill_value="extrapolate")(
            self.n_stars
        )

        if self.verbose:
            info(f"threshold = {self.threshold:.2f}")

    def regions(self, image: Image, threshold=None):
        """
        Identify and return regions in the image data that exceed a specified threshold.

        This function processes the image data to identify connected regions that are above
        a calculated or specified threshold. Regions are filtered based on their area and
        major axis length.

        Parameters
        ----------
        image : Image
            The image object containing the data to analyze.
        threshold : float, optional
            The detection threshold. If not provided, the function will use the object's
            default threshold value.

        Returns
        -------
        regions : list
            A list of `regionprops` objects representing the detected regions that meet
            the specified criteria for area and major axis length.
        """

        flat_data = image.data.flatten()
        median = np.nanmedian(flat_data)
        if threshold is None:
            threshold = self.threshold

        flat_data = flat_data[np.abs(flat_data - median) < np.nanstd(flat_data)]
        threshold = threshold * np.nanstd(flat_data) + median

        regions = regionprops(label(image.data > threshold), image.data)
        regions = [
            r
            for r in regions
            if r.area >= self.min_area and r.axis_major_length >= self.minor_length
        ]
        if self.min_axis_ratio == 0:
            self._record_axis_ratio_rejections(image, [], len(regions))
        else:
            rejected = [r for r in regions if _axis_ratio(r) < self.min_axis_ratio]
            regions = [r for r in regions if _axis_ratio(r) >= self.min_axis_ratio]
            self._record_axis_ratio_rejections(
                image, rejected, len(regions) + len(rejected)
            )
        return self._without_compact(image, regions)

    def _without_compact(self, image, regions):
        """Drop regions too compact for their peak (``min_area_sigma``) and
        store them in ``image.computed["compact_rejected"]``."""
        compact = too_compact(
            [r.area for r in regions],
            [r.intensity_max for r in regions],
            self.min_area_sigma,
        )
        records = [
            {
                "x": float(r.centroid[1]),
                "y": float(r.centroid[0]),
                "peak": float(r.intensity_max),
                "area": float(r.area),
            }
            for r, is_compact in zip(regions, compact)
            if is_compact
        ]
        if hasattr(image, "computed"):
            image.computed["compact_rejected"] = records
        if records:
            logging.getLogger("prose").debug(
                f"min_area_sigma={self.min_area_sigma:g} rejected {len(records)} "
                "compact detection(s): "
                + ", ".join(
                    f"({d['x']:.0f}, {d['y']:.0f}) peak={d['peak']:.0f} "
                    f"area={d['area']:.0f}"
                    for d in records
                )
            )
        return [r for r, is_compact in zip(regions, compact) if not is_compact]

    def _record_axis_ratio_rejections(self, image, rejected, n_candidates):
        """Store regions removed by ``min_axis_ratio`` on the image and log them.

        Logs the list at DEBUG, and WARNs when the cut removes at least
        ``AXIS_RATIO_WARN_MIN`` regions and more than ``AXIS_RATIO_WARN_FRACTION``
        of the candidates, which suggests real (e.g. trailed) stars are lost.
        One-pixel-wide strips, such as detector edges, count as neither.
        """
        records = [
            {
                "x": float(r.centroid[1]),
                "y": float(r.centroid[0]),
                "peak": float(r.intensity_max),
                "area": float(r.area),
                "axis_ratio": _axis_ratio(r),
            }
            for r in rejected
        ]
        if hasattr(image, "computed"):
            image.computed["axis_ratio_rejected"] = records
        if not records:
            return
        logger = logging.getLogger("prose")
        logger.debug(
            f"min_axis_ratio={self.min_axis_ratio:g} rejected {len(records)} "
            "detection(s): "
            + ", ".join(
                f"({d['x']:.0f}, {d['y']:.0f}) b/a={d['axis_ratio']:.2f}"
                for d in records
            )
        )
        n_strips = sum(d["axis_ratio"] < AXIS_RATIO_STRIP for d in records)
        n_removed = len(records) - n_strips
        n_possible_stars = n_candidates - n_strips
        if (
            n_removed >= AXIS_RATIO_WARN_MIN
            and n_removed > AXIS_RATIO_WARN_FRACTION * n_possible_stars
        ):
            logger.warning(
                f"min_axis_ratio={self.min_axis_ratio:g} rejected {n_removed} "
                f"of {n_possible_stars} detections; if stars are trailed or "
                "defocused, lower or disable the cut"
            )

    @property
    def citations(self):
        return super().citations + ["scikit-image"]


class AutoSourceDetection(_SourceDetection):
    def __init__(
        self,
        threshold=4,
        n=None,
        sort=True,
        min_separation=None,
        name=None,
        min_area=0,
        minor_length=0,
        min_sources=0,
        min_axis_ratio=0.0,
        min_area_sigma=0.0,
    ):
        """Detect all sources.

        |read| :code:`Image.data`

        |write| :code:`Image.sources`

        Parameters
        ----------
        threshold : float, optional
            detection threshold for sources, by default 4
        n : int, optional
            number of sources to detect, by default None
        sort : bool, optional
            whether to sort per ADU peak value (from the greatest), by default True
        min_separation : float, optional
            minimum separation in pixels from one source to the other. Between two sources, greater ADU is kept, by default None
        min_area : str, optional
            minimum area in pixels of the sources to detect, by default 0
        minor_length : str, optional
            minimum length of semi-major axis of sources to detect, by default 0
        min_sources : int, optional
            minimum number of sources to detect. If fewer are found, the image is discarded, by default 0
        name : str, optional
            name of the block, by default None
        min_axis_ratio : float, optional
            minimum minor/major axis ratio of a detection, by default 0 (no cut)
        min_area_sigma : float, optional
            rejects detections this many robust sigma too small in area for
            their peak, such as cosmic rays; about 10, by default 0 (no cut)
        """
        super().__init__(
            threshold=threshold,
            n=n,
            sort=sort,
            min_separation=min_separation,
            name=name,
            min_area=min_area,
            minor_length=minor_length,
            min_sources=min_sources,
            min_axis_ratio=min_axis_ratio,
            min_area_sigma=min_area_sigma,
        )

    def run(self, image):
        regions = self.regions(image)
        sources = np.array([auto_source(region) for region in regions])
        image.sources = Sources(self.clean(sources))


class PointSourceDetection(_SourceDetection):
    def __init__(
        self, unit_euler=False, min_area=3, minor_length=2, min_sources=0, **kwargs
    ):
        """Detect point sources (as :py:class:`~prose.core.source.PointSource`).

        |read| :code:`Image.data`

        |write| :code:`Image.sources`

        Parameters
        ----------
        unit_euler : bool, optional
            whether to consider sources with euler number == 1, by default False
        min_area : str, optional
            minimum area in pixels of the sources to detect, by default 0
        minor_length : str, optional
            minimum length of semi-major axis of sources to detect, by default 0
        min_sources : int, optional
            minimum number of sources to detect. If fewer are found, the image is discarded, by default 0
        threshold : float, optional
            detection threshold for sources, by default 4
        n : int, optional
            number of sources to detect, by default None
        sort : bool, optional
            whether to sort per ADU peak value (from the greatest), by default True
        min_separation : float, optional
            minimum separation in pixels from one source to the other. Between two sources, greater ADU is kept, by default None
        min_axis_ratio : float, optional
            minimum minor/major axis ratio of a detection; about 0.1 rejects
            meteor and satellite streaks, by default 0 (no cut)
        min_area_sigma : float, optional
            rejects detections this many robust sigma too small in area for
            their peak, such as cosmic rays; about 10, by default 0 (no cut)
        name : str, optional
            name of the block, by default None
        """

        super().__init__(
            min_area=min_area,
            minor_length=minor_length,
            min_sources=min_sources,
            **kwargs,
        )
        self.unit_euler = unit_euler
        self.min_area = min_area
        self.minor_length = minor_length

    def run(self, image):
        """
        Detect point sources in the given image and update the image's sources attribute.

        Parameters
        ----------
        image : Image
            The image in which to detect point sources. The image's data is used for
            detection, and the detected sources are stored back in the image.

        Notes
        -----
        If `unit_euler` is set to True, only sources with an Euler number of 1 are considered.
        The detected sources are cleaned and stored as `PointSource` objects.
        """
        regions = self.regions(image)
        if self.unit_euler:
            idxs = np.flatnonzero([r.euler_number == 1 for r in regions])
            regions = [regions[i] for i in idxs]

        sources = Sources(
            np.array([PointSource.from_region(region) for region in regions])
        )
        image.sources = Sources(self.clean(sources), type="PointSource")


class TraceDetection(_SourceDetection):
    def __init__(self, minor_length=5, **kwargs):
        """Detect trace sources  (as :py:class:`~prose.core.source.TraceSource`)

        Parameters
        ----------
        minor_length : str, optional
            minimum length of semi-major axis of sources to detect, by default 0
        min_area : str, optional
            minimum area in pixels of the sources to detect, by default 0
        threshold : float, optional
            detection threshold for sources, by default 4
        n : int, optional
            number of sources to detect, by default None
        sort : bool, optional
            whether to sort per ADU peak value (from the greatest), by default True
        min_separation : float, optional
            minimum separation in pixels from one source to the other. Between two sources, greater ADU is kept, by default None
        name : str, optional
            name of the block, by default None
        """
        super().__init__(minor_length=minor_length, **kwargs)

    def run(self, image):
        regions = self.regions(image)
        sources = np.array([TraceSource.from_region(region) for region in regions])
        image.sources = Sources(sources)


# backward compatibility
class SegmentedPeaks(PointSourceDetection):
    def __init__(
        self, unit_euler=False, min_area=3, minor_length=2, n_stars=None, **kwargs
    ):
        """Detect point sources (backward compatibility)

        Same as :py:class:`~prose.blocks.PointSourceDetection`
        """

        super().__init__(
            n=n_stars, min_area=min_area, minor_length=minor_length, **kwargs
        )
        self.unit_euler = unit_euler
        self.min_area = min_area
        self.minor_length = minor_length


MIN_PEAK_RADIUS_PIX = 1.0  # smallest peak-search radius [pix]
DEFAULT_PEAK_RADIUS_PIX = 5.0  # half-width of the former fixed 11x11 box [pix]


def peak_in_circle(data: np.ndarray, x: float, y: float, radius: float) -> float:
    """Max finite pixel within ``radius`` of ``(x, y)``; NaN if none.

    The value includes the sky (not background-subtracted).
    """
    ny, nx = data.shape
    x0, x1 = max(0, int(np.floor(x - radius))), min(nx, int(np.ceil(x + radius)) + 1)
    y0, y1 = max(0, int(np.floor(y - radius))), min(ny, int(np.ceil(y + radius)) + 1)
    if x0 >= x1 or y0 >= y1:
        return float("nan")
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = np.hypot(xx - x, yy - y) <= radius
    values = data[y0:y1, x0:x1][inside]
    values = values[np.isfinite(values)]
    return float(values.max()) if values.size else float("nan")


class Peaks(Block):
    """Peak pixel of each source within a circular aperture.

    A circle (not a fixed box) lets the search follow the photometric
    aperture, so the bright ring of a defocused star is included while
    neighbours outside the aperture are not.

    |write| ``Image.peaks`` (NaN for sources with no finite pixel) and
    ``Image.peak_radius`` (the radius used, in pixels)

    Parameters
    ----------
    radius : float, optional
        Search radius; pixels, or FWHM units when ``scale`` is True. By
        default 5 px, the half-width of the former fixed 11x11 box.
    scale : bool, optional
        Multiply ``radius`` by ``Image.fwhm``, as ``AperturePhotometry`` does.
    shape : int, optional
        Deprecated. Former square-box size; mapped to ``radius = shape // 2``.
    """

    def __init__(
        self,
        radius: float = DEFAULT_PEAK_RADIUS_PIX,
        scale: bool = False,
        shape: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if shape is not None:
            warnings.warn(
                "Peaks(shape=...) is deprecated; pass radius=... (pixels) instead",
                DeprecationWarning,
                stacklevel=2,
            )
            radius = shape // 2
        self.radius = float(radius)
        self.scale = scale

    def _radius_pix(self, image) -> float:
        r = self.radius * float(image.fwhm) if self.scale else self.radius
        return max(MIN_PEAK_RADIUS_PIX, r)

    def run(self, image, **kwargs):
        radius = self._radius_pix(image)
        image.computed["peaks"] = np.array(
            [peak_in_circle(image.data, x, y, radius) for x, y in image.sources.coords]
        )
        image.computed["peak_radius"] = radius


class _SimplePointSourceDetection(_SourceDetection):
    def __init__(
        self, n_stars=None, min_separation=None, sort=True, min_sources=0, name=None
    ):
        super().__init__(
            n=n_stars,
            sort=sort,
            min_separation=min_separation,
            min_sources=min_sources,
            name=name,
        )

    def run(self, image):
        coordinates, peaks = self.detect(image)
        sources = np.array(
            [PointSource(coords=c, peak=p) for c, p in zip(coordinates, peaks)]
        )
        image.sources = Sources(self.clean(sources), type="PointSource")


class DAOFindStars(_SimplePointSourceDetection):
    """
    DAOPHOT stars detection with :code:`photutils` implementation.

    |write| ``Image.stars_coords`` and ``Image.peaks``

    Parameters
    ----------
    sigma_clip : float, optional
        sigma clipping factor used to evaluate background, by default 2.5
    lower_snr : int, optional
        minimum snr (as source_flux/background), by default 5
    fwhm : int, optional
        typical fwhm of image psf, by default 5
    n_stars : int, optional
        maximum number of stars to consider, by default None
    min_separation : float, optional
        minimum separation between sources, by default 5.0. If less than that, close sources are merged
    sort : bool, optional
        whether to sort stars coordinates from the highest to the lowest intensity, by default True
    min_sources : int, optional
        minimum number of sources to detect. If fewer are found, the image is discarded, by default 0
    """

    def __init__(
        self,
        sigma_clip=2.5,
        lower_snr=5,
        fwhm=5,
        n_stars=None,
        min_separation=None,
        sort=True,
        min_sources=0,
        name=None,
    ):
        super().__init__(
            n_stars=n_stars,
            sort=sort,
            min_separation=min_separation,
            min_sources=min_sources,
            name=name,
        )
        self.sigma_clip = sigma_clip
        self.lower_snr = lower_snr
        self.fwhm = fwhm

    def detect(self, image):
        _, median, std = sigma_clipped_stats(image.data, sigma=self.sigma_clip)
        finder = DAOStarFinder(fwhm=self.fwhm, threshold=self.lower_snr * std)
        sources = finder(image.data - median)

        if sources is None:
            return np.empty((0, 2)), np.empty(0)

        coordinates = np.transpose(
            np.array([sources["xcentroid"].data, sources["ycentroid"].data])
        )
        peaks = sources["peak"]

        return coordinates, peaks


try:
    from sep import extract
except ImportError as e:
    raise ImportError("sep is not installed. Install it with: pip install sep") from e


class SEDetection(_SimplePointSourceDetection):
    def __init__(
        self,
        threshold=2.5,
        n_stars=None,
        min_separation=None,
        sort=True,
        min_sources=0,
        name=None,
    ):
        """
        Source Extractor detection.

        |write| ``Image.sources`` and ``Image.peaks``

        Parameters
        ----------
        threshold : float, optional
            threshold factor for which to consider pixel as potential sources, by default 1.5
        n_stars : int, optional
            maximum number of stars to consider, by default None
        min_separation : float, optional
            minimum separation between sources, by default 5.0. If less than that, close sources are merged
        sort : bool, optional
            whether to sort stars coordinates from the highest to the lowest intensity, by default True
        min_sources : int, optional
            minimum number of sources to detect. If fewer are found, the image is discarded, by default 0
        """

        super().__init__(
            n_stars=n_stars,
            sort=sort,
            min_separation=min_separation,
            min_sources=min_sources,
            name=name,
        )
        self.threshold = threshold

    def detect(self, image):
        data = image.data.astype(image.data.dtype.newbyteorder("="))
        sep_data = extract(data, self.threshold * np.median(data))
        coordinates = np.array([sep_data["x"], sep_data["y"]]).T
        fluxes = np.array(sep_data["flux"])

        return coordinates, fluxes

    @property
    def citations(self):
        return super().citations + ["sep"]


class AlignSources(Block):
    pass  # TODO

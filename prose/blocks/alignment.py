import logging

import numpy as np
from astropy.wcs.utils import fit_wcs_from_points
from scipy.spatial import cKDTree
from skimage.transform import warp

from prose.blocks.geometry import ComputeTransformTwirl, _matched_pairs
from prose.core import Block, Image

__all__ = ["TransformData", "AlignReferenceSources", "AlignReferenceWCS"]

logger = logging.getLogger(__name__)

# A translation fitted to two stars matches both by construction, so a third
# star is the first independent evidence that the alignment is right.
MIN_ALIGNED_STARS = 3


def _required_matches(n_detected: int, n_reference: int, tolerance: float) -> float:
    """Distinct reference stars that must match for a frame to be kept.

    The requirement is ``tolerance`` times the shorter list, because spurious
    detections cannot have a counterpart in the reference. It is at least
    ``MIN_ALIGNED_STARS``, except in frames with so few detections that
    ``tolerance * n_detected`` is already lower.
    """
    shared = min(n_detected, n_reference)
    return min(
        tolerance * n_detected,
        n_reference,
        max(MIN_ALIGNED_STARS, tolerance * shared),
    )


# TODO test inverse
class TransformData(Block):
    def __init__(self, inverse=False, name=None):
        """Transform image data using its transform

        |read| :code:`Image.transform`

        |modify|

        Parameters
        ----------
        inverse: bool, optional
            whether to apply the inverse of the image transform by default False
        name : str, optional
            name of the block, by default None
        """
        super().__init__(name, read=["transform"])
        self.inverse = inverse

    def run(self, image: Image):
        """
        Apply the image transformation to its data.

        This method uses the image's transformation matrix to warp the image data.
        If the `inverse` attribute is set to True, the inverse of the transformation
        is applied. The transformed data replaces the original data in the image.
        If a linear algebra error occurs (e.g., due to a singular matrix), the image
        is marked to be discarded.

        Parameters
        ----------
        image : Image
            The image object whose data is to be transformed.
        """

        try:
            image.data = warp(
                image.data,
                image.transform.inverse if self.inverse else image.transform,
                cval=np.nanmedian(image.data),
                output_shape=image.shape,
            )
        except np.linalg.LinAlgError:
            image.discard = True

    @property
    def citations(self) -> list:
        return super().citations + ["scikit-image"]


class AlignReferenceSources(Block):
    def __init__(
        self,
        reference: Image,
        name=None,
        verbose=False,
        discard_tolerance=0.5,
        match_tolerance=5,
    ):
        """Set Image sources to reference sources (from a reference Image)
        aligned to the Image

        |read| :code:`Image.transform`, :code:`Image.sources`

        |write| :code:`Image.sources`

        Parameters
        ----------
        reference : Image
            reference image containing sources
        name : _type_, optional
            _description_, by default None
        verbose : bool, optional
            _description_, by default False
        discard_tolerance: float, optional
            fraction of sources that must match to keep the image, relative to
            the shorter of the image and reference source lists. At least three
            distinct stars must match, unless the image has very few detections.
        match_tolerance: float, optional
            maximum distance between matched sources in pixels, default 5
        """
        super().__init__(name, verbose, read=["transform", "sources"])
        self.reference_sources = reference.sources
        self._parallel_friendly = True
        self.discard_tolerance = discard_tolerance
        self.match_tolerance = match_tolerance
        self._transform_block = ComputeTransformTwirl(reference)

    def run(self, image: Image):
        """
        Align the sources of an image to the sources of a reference image.

        This method uses the transformation matrix of the image to align its sources
        with the sources of a reference image. If the image has not been transformed,
        the transformation is computed using a helper block. The alignment is performed
        by applying the inverse transformation to the coordinates of the reference sources.
        The image may be discarded if the number of matched sources is below a specified
        tolerance.

        Parameters
        ----------
        image : Image
            The image object whose sources are to be aligned.

        Raises
        ------
        AttributeError
            If the image does not have the necessary attributes.
        """
        if not image.discard:
            sources = self.reference_sources.copy()

            # backwards compatibility
            if "transform" not in image.computed:
                self._transform_block.run(image)

            try:
                new_sources_coords = image.transform.inverse(sources.coords.copy())
            except np.linalg.LinAlgError:
                image.discard = True
                return

            # check if alignment potentially failed
            if self.discard_tolerance is not None:
                matches = len(
                    _matched_pairs(
                        image.sources.coords,
                        cKDTree(new_sources_coords),
                        self.match_tolerance,
                    )
                )
                threshold = _required_matches(
                    len(image.sources),
                    len(self.reference_sources),
                    self.discard_tolerance,
                )
                if matches < threshold:
                    logger.warning(
                        "AlignReferenceSources discarded image: "
                        f"matches={matches}, threshold={threshold:.1f}, "
                        f"image_sources={len(image.sources)}, "
                        f"reference_sources={len(self.reference_sources)}, "
                        f"match_tolerance={self.match_tolerance}"
                    )
                    image.discard = True

            sources.coords = new_sources_coords
            image.sources = sources

    @property
    def citations(self) -> list:
        return super().citations + ["scikit-image"]


class AlignReferenceWCS(Block):
    def __init__(self, reference: Image, name=None, verbose=False, n=6):
        """Create WCS based on a reference containing a valid WCS.

        To use this block, Image sources must match the sources from the reference (e.g. using AlignReferenceSources),
        i.e. same sources should be found at a given index in both images.

        |read| :code:`Image.sources`

        |write| :code:`Image.wcs`

        Parameters
        ----------
        reference : Image
            reference image containing a valid WCS
        n : int, optional
            number of stars used to match WCS, by default 6
        """
        super().__init__(name, verbose, read=["sources"])
        self.reference = reference
        assert reference.plate_solved, "reference must have valid WCS"
        self.n = n

    def run(self, image: Image):
        """
        Compute WCS based on a reference containing a valid WCS.

        To use this block, Image sources must match the sources from the reference (e.g. using AlignReferenceSources),
        i.e. same sources should be found at a given index in both images.

        Parameters
        ----------
        image: Image
            image to be plate solved
        """
        ref_skycoords = self.reference.wcs.pixel_to_world(
            *self.reference.sources.coords[0 : self.n].T
        )
        image.wcs = fit_wcs_from_points(
            image.sources.coords[0 : self.n].T, ref_skycoords
        )

    @property
    def citations(self) -> list:
        return super().citations + ["astropy"]

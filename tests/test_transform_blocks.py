import numpy as np
import pytest
from skimage import transform

from prose import Image, blocks
from prose.core import Sources


@pytest.mark.parametrize("use_wcs", [True, False])
def test_three_star_alignment_preserves_reference_order(use_wcs):
    """Three stars cannot form a twirl quad: celestial WCS aligns the frame when
    both images have it, and a verified translation aligns it otherwise."""
    from astropy.wcs import WCS

    coords = np.array([[12.0, 13.0], [24.0, 28.0], [32.0, 16.0]])
    offset = np.array([2.0, -1.0])
    ref = Image(np.zeros((40, 40)), _sources=Sources(coords))
    frame = Image(np.zeros((40, 40)), _sources=Sources((coords + offset)[::-1]))
    if use_wcs:
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.cdelt = [-0.001, 0.001]
        ref.wcs = wcs
        frame.wcs = wcs.deepcopy()
        frame.wcs.wcs.crpix += offset

    blocks.ComputeTransformTwirl(ref, n=3).run(frame)
    blocks.AlignReferenceSources(ref).run(frame)
    assert not frame.discard
    np.testing.assert_allclose(frame.sources.coords, coords + offset, atol=1e-6)


def test_transform_twirl_block(n=30):
    np.random.seed(n)
    original_transform = transform.AffineTransform(
        rotation=np.pi / 3, translation=(100, 100), scale=14.598
    )

    original_coords = np.random.rand(n, 2) * 1000
    original_image = Image(_sources=Sources(original_coords))

    transformed_image = Image(
        _sources=Sources(original_transform.inverse(original_coords))
    )

    block_transform = blocks.geometry.ComputeTransformTwirl(original_image)
    computed_transform = block_transform(transformed_image).transform

    assert computed_transform.rotation == pytest.approx(original_transform.rotation)
    assert computed_transform.translation == pytest.approx(
        original_transform.translation
    )
    assert computed_transform.scale == pytest.approx(original_transform.scale)


def test_transform_xyhift_block(n=100):
    np.random.seed(n)
    original_transform = transform.AffineTransform(translation=(132.45, 10.56))

    original_coords = np.random.rand(n, 2) * 1000
    original_image = Image(_sources=Sources(original_coords))

    transformed_image = Image(
        _sources=Sources(original_transform.inverse(original_coords))
    )

    block_transform = blocks.geometry.ComputeTransformXYShift(original_image)
    computed_transform = block_transform(transformed_image).transform

    assert computed_transform.translation == pytest.approx(
        original_transform.translation
    )


def test_align_reference_sources(n=30):
    np.random.seed(n)
    original_transform = transform.AffineTransform(
        rotation=np.pi / 3, translation=(100, 100), scale=14.598
    )

    original_coords = np.random.rand(n, 2) * 1000
    original_image = Image(_sources=Sources(original_coords))

    transformed_image = Image(
        _sources=Sources(original_transform(original_coords[0:6]))
    )

    block_align = blocks.alignment.AlignReferenceSources(original_image)
    blocks.ComputeTransformTwirl(original_image).run(transformed_image)
    block_align.run(transformed_image)
    computed_sources_coords = transformed_image.sources.coords

    np.testing.assert_allclose(
        transformed_image.transform(computed_sources_coords), original_coords
    )


def test_align_reference_sources_backward_compat(n=30):
    np.random.seed(n)
    original_transform = transform.AffineTransform(
        rotation=np.pi / 3, translation=(100, 100), scale=14.598
    )

    original_coords = np.random.rand(n, 2) * 1000
    original_image = Image(_sources=Sources(original_coords))

    transformed_image = Image(
        _sources=Sources(original_transform(original_coords[0:6]))
    )
    # backward compatibility
    transformed_image = Image(
        _sources=Sources(original_transform(original_coords[0:6]))
    )

    blocks.alignment.AlignReferenceSources(original_image).run(transformed_image)
    computed_sources_coords = transformed_image.sources.coords

    np.testing.assert_allclose(
        transformed_image.transform(computed_sources_coords), original_coords
    )


def test_align_reference_sources_tolerance_boundary():
    reference_coords = np.column_stack((np.arange(40.0), np.zeros(40)))
    image_coords = reference_coords.copy()
    image_coords[17:] += np.array([1000.0, 1000.0])

    strict = Image(_sources=Sources(image_coords))
    strict.transform = transform.AffineTransform()
    blocks.alignment.AlignReferenceSources(
        Image(_sources=Sources(reference_coords)), discard_tolerance=0.5
    ).run(strict)

    relaxed = Image(_sources=Sources(image_coords))
    relaxed.transform = transform.AffineTransform()
    blocks.alignment.AlignReferenceSources(
        Image(_sources=Sources(reference_coords)), discard_tolerance=0.4
    ).run(relaxed)

    assert strict.discard is True
    assert relaxed.discard is False


def _align(reference, detections, shift=(0.0, 0.0), tolerance=0.4):
    frame = Image(_sources=Sources(np.asarray(detections, dtype=float)))
    frame.transform = transform.AffineTransform(translation=shift)
    blocks.AlignReferenceSources(
        Image(_sources=Sources(np.asarray(reference, dtype=float))),
        discard_tolerance=tolerance,
    ).run(frame)
    return frame


SPARSE_REFERENCE = np.array(
    [[200, 300], [600, 250], [450, 700], [10, 990], [900, 900]], dtype=float
)
SPURIOUS = np.array(
    [[100 + 90 * i, 480 + 7 * (-1) ** i] for i in range(9)], dtype=float
)


@pytest.mark.parametrize("n_spurious", [4, 5, 6, 9])
def test_spurious_detections_do_not_discard_an_aligned_sparse_frame(n_spurious):
    """Three real stars of a five-source reference match (#149)."""
    drift = np.array([4.0, -3.0])
    detections = np.vstack([SPARSE_REFERENCE[:3] + drift, SPURIOUS[:n_spurious]])
    frame = _align(SPARSE_REFERENCE, detections, shift=-drift)
    assert not frame.discard
    np.testing.assert_allclose(frame.sources.coords, SPARSE_REFERENCE + drift)


def test_wrong_transform_is_discarded_in_a_sparse_field():
    detections = np.vstack([SPARSE_REFERENCE[:3], SPURIOUS[:5]])
    assert _align(SPARSE_REFERENCE, detections, shift=(60.0, 40.0)).discard


def test_two_star_coincidence_is_discarded_in_a_sparse_field():
    # Any translation fitted to two stars matches both of them by construction.
    detections = np.vstack([SPARSE_REFERENCE[:2], SPURIOUS[:6]])
    assert _align(SPARSE_REFERENCE, detections).discard


def test_split_detections_of_one_star_count_once():
    detections = np.vstack(
        [SPARSE_REFERENCE[:2], SPARSE_REFERENCE[:1] + 2.0, SPURIOUS[:5]]
    )
    assert _align(SPARSE_REFERENCE, detections).discard


def test_wrong_transform_is_discarded_in_a_crowded_field():
    stars = np.random.default_rng(149).uniform(0, 1000, (60, 2))
    assert not _align(stars[:40], stars).discard
    assert _align(stars[:40], stars, shift=(150.0, 90.0)).discard


def test_weak_twirl_candidate_defers_to_valid_wcs():
    from astropy.wcs import WCS

    stars, extra = np.random.default_rng(0).uniform(5, 507, (2, 15, 2))
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [256, 256]
    wcs.wcs.cdelt = [-0.001, 0.001]
    ref = Image(np.zeros((512, 512)), _sources=Sources(stars))
    frame = Image(np.zeros((512, 512)), _sources=Sources(np.vstack([extra, stars])))
    ref.wcs = wcs
    frame.wcs = wcs.deepcopy()
    solver = blocks.ComputeTransformTwirl(ref, n=15)
    assert solver.solve(extra) is None
    assert solver.solve(frame.sources.coords) is None
    solver.run(frame)
    blocks.AlignReferenceSources(ref, discard_tolerance=0.4).run(frame)
    assert not frame.discard
    np.testing.assert_allclose(frame.sources.coords, stars, atol=1e-8)


def test_quad_cap_keeps_full_catalog_for_partial_overlap(monkeypatch):
    from prose.blocks import geometry

    stars, extra = np.random.default_rng(21).uniform(5, 507, (2, 40, 2))
    # Only six of the seeded stars correspond. Sixteen more matches outside
    # the seed support the transform in the full catalogs.
    shift = np.array([12.0, -8.0])
    science = extra.copy()
    science[:6] = stars[:6][::-1] + shift
    science[15:31] = stars[15:31][::-1] + shift
    sizes = []
    hashes = geometry.quads.hashes

    def record(coords):
        sizes.append(len(coords))
        return hashes(coords)

    monkeypatch.setattr(geometry.quads, "hashes", record)
    ref = Image(_sources=Sources(stars))
    solver = blocks.ComputeTransformTwirl(ref, n=40)
    matrix = solver.solve(science)
    assert sizes == [15, 15, 15]  # reference, science, reversed science
    assert matrix is not None
    np.testing.assert_allclose(
        transform.AffineTransform(matrix)(stars), stars + shift, atol=1e-8
    )


def test_twirl_rechecks_support_after_refinement(monkeypatch):
    from prose.blocks import geometry

    stars = np.random.default_rng(42).uniform(5, 507, (9, 2))
    solver = blocks.ComputeTransformTwirl(Image(_sources=Sources(stars)))
    fit = geometry.get_transform_matrix

    def failed_refinement(source, destination):
        matrix = fit(source, destination)
        if len(source) > 4:
            matrix[:2, 2] += 1000
        return matrix

    monkeypatch.setattr(geometry, "get_transform_matrix", failed_refinement)
    assert solver.solve(stars, refine=False) is not None
    assert solver.solve(stars) is None

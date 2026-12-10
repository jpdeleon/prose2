"""Run the real-night regression with only the MuSCAT4 z-camera refit unavailable."""

from unittest.mock import patch

from prose import reference_wcs
from prose.scripts import run_photometry as rp


def main():
    check = rp.check_reference_wcs

    def check_camera(ref, target_coord, pixel_scale, label):
        # ep09 is the z_narrow detector on the TOI-5012 night. Keep its
        # measured header residuals and the ordinary fallback decision.
        if "-ep09-" in label:
            with (
                patch.object(
                    reference_wcs, "_refit_from_header_matches", return_value=None
                ),
                patch.object(reference_wcs, "solve_wcs", return_value=None),
            ):
                return check(ref, target_coord, pixel_scale, label)
        return check(ref, target_coord, pixel_scale, label)

    with patch.object(rp, "check_reference_wcs", check_camera):
        return rp.main()


if __name__ == "__main__":
    raise SystemExit(main())

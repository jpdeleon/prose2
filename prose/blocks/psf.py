import numpy as np

from prose import Block, Image

try:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jaxopt import ScipyMinimize
except ModuleNotFoundError:
    pass

from astropy.stats import gaussian_sigma_to_fwhm
from scipy.optimize import minimize

__all__ = ["MedianEPSF", "JAXGaussian2D", "JAXMoffat2D", "Gaussian2D", "Moffat2D"]


def moments(data):
    """Returns (height, x, y, width_x, width_y)
    the gaussian parameters of a 2D distribution by calculating its
    moments"""
    if data is None or data.size == 0 or np.all(np.isnan(data)):
        sh = data.shape if (data is not None and len(data.shape) > 0) else (21, 21)
        w = max(sh)
        return {
            "amplitude": 1.0,
            "x": sh[0] / 2.0,
            "y": sh[1] / 2.0,
            "sigma_x": w / 4.0,
            "sigma_y": w / 4.0,
            "background": 0.0,
            "theta": 0.0,
            "beta": 3.0,
        }

    if np.any(np.isnan(data)):
        data = np.nan_to_num(data, nan=0.0)

    height = data.max()
    background = data.min()
    data = data - np.min(data)
    total = data.sum()
    if total == 0:
        sh = data.shape
        w = max(sh)
        return {
            "amplitude": 1.0,
            "x": sh[0] / 2.0,
            "y": sh[1] / 2.0,
            "sigma_x": w / 4.0,
            "sigma_y": w / 4.0,
            "background": background,
            "theta": 0.0,
            "beta": 3.0,
        }

    x, y = np.indices(data.shape)
    x = (x * data).sum() / total
    y = (y * data).sum() / total

    if np.isnan(x) or np.isnan(y):
        sh = data.shape
        x = sh[0] / 2.0
        y = sh[1] / 2.0

    col = data[:, int(y)]
    col_sum = col.sum()
    if col_sum == 0:
        width_x = 1.0
    else:
        width_x = np.sqrt(abs((np.arange(col.size) - y) ** 2 * col).sum() / col_sum)

    row = data[int(x), :]
    row_sum = row.sum()
    if row_sum == 0:
        width_y = 1.0
    else:
        width_y = np.sqrt(abs((np.arange(row.size) - x) ** 2 * row).sum() / row_sum)

    width_x /= gaussian_sigma_to_fwhm
    width_y /= gaussian_sigma_to_fwhm
    return {
        "amplitude": height,
        "x": x,
        "y": y,
        "sigma_x": width_x,
        "sigma_y": width_y,
        "background": background,
        "theta": 0.0,
        "beta": 3.0,
    }


def moffat_fwhm(alpha, beta):
    """FWHM of a Moffat profile ``(1 + (r / alpha) ** 2) ** -beta``.

    The profile falls to half its peak at ``r = alpha * sqrt(2 ** (1 / beta) - 1)``.
    """
    return 2 * alpha * np.sqrt(np.power(2.0, 1.0 / beta) - 1)


def _background_bounds(data):
    """Fit bounds of the PSF background; negative only for a negative sky."""
    lower = np.min(data) if np.median(data) < 0 else 0
    return lower, np.mean(data)


class MedianEPSF(Block):
    def __init__(self, max_sources=1, normalize=True, name=None):
        """Stack cutouts into :code:`Image.epsf`: a median effective PSF

        |read| Image.cutouts

        |write| Image.epsf

        Parameters
        ----------
        max_sources : int, optional
            maximum number of sources in a cutout for the cutout to be used, by default 1
        normalize : bool, optional
            whether to normalize cutouts to form a normalized EPSF, by default True
        """
        super().__init__(name=name, read=["cutouts"])
        self.max_sources = max_sources
        self.normalize = normalize
        self._parallel_friendly = True

    def run(self, image):
        """
        Compute the median effective PSF from all cutouts.

        Parameters
        ----------
        image : Image
            input image

        Notes
        -----
        This block is parallel-friendly.
        """
        good_cutouts = np.array(
            [c.data for c in image.cutouts if len(c.sources) <= self.max_sources]
        )
        if len(good_cutouts) == 0:
            shape = image.cutouts[0].data.shape if len(image.cutouts) > 0 else (21, 21)
            epsf = np.zeros(shape)
        else:
            if self.normalize:
                maxs = np.nanmax(good_cutouts, (1, 2))
                maxs = np.where(maxs == 0, 1.0, maxs)
                good_cutouts = good_cutouts / maxs[:, None, None]
            epsf = np.nanmedian(good_cutouts, 0)
            epsf = np.nan_to_num(epsf, nan=0.0)
        image.epsf = Image(epsf)
        image.set("epsf_n_sources", len(good_cutouts))


class _PSFModelBase(Block):
    def __init__(self, reference_image=None, name=None, verbose=False):
        """The base block for PSF fitting.

        In this class:

        - self._opt_model is the model that goes into optimization
        - self.model is a model that is expecting a dict of params as input
        - self.model_function return the model function that goes into optimization


        Parameters
        ----------
        reference_image : _type_, optional
            _description_, by default None
        name : _type_, optional
            _description_, by default None
        verbose : bool, optional
            _description_, by default False
        """
        super().__init__(name, verbose, read=["epsf"])
        self._init = reference_image.epsf.params if reference_image else None
        self.shape = (0, 0)  # reference_image.epsf.shape if reference_image else None
        self.x, self.y = None, None
        self._last_init = None
        self._parallel_friendly = True

    def run(self, image: Image):
        if np.any(np.isnan(image.epsf.data)):
            image.epsf.data = np.nan_to_num(image.epsf.data, nan=0.0)

        # Rebuild the model grid when either dimension changes, and drop the
        # previous fit: its centre is in the old stamp's pixels.
        if not np.array_equal(image.epsf.shape, self.shape):
            self._last_init = None
            self.shape = image.epsf.shape
            self.x, self.y = np.indices(self.shape)
            self._opt_model = self.model_function()

        if self._last_init is None:
            init = moments(image.epsf.data)
            self._last_init = init

        params = self.optimize(image.epsf.data)
        image.epsf.params = params
        image.epsf.model = self.model
        image.epsf.fwhm = self.fwhm(params)
        image.fwhm = image.epsf.fwhm
        self._last_init = params

    def fwhm(self, params: dict) -> float:
        """FWHM of the fitted profile, averaged over its two axes.

        ``sigma_x`` and ``sigma_y`` are Gaussian standard deviations here;
        Moffat models override this because there they are the core width.
        """
        return gaussian_sigma_to_fwhm * np.mean([params["sigma_x"], params["sigma_y"]])

    @property
    def model(self):
        return self.model_function()

    @property
    def citations(self) -> list:
        return super().citations + ["astropy", "scipy"]


class _MoffatFWHM:
    """FWHM for models whose ``sigma_x``/``sigma_y`` are the Moffat core width."""

    def fwhm(self, params: dict) -> float:
        alpha = np.mean(np.abs([params["sigma_x"], params["sigma_y"]]))
        return float(moffat_fwhm(alpha, params["beta"]))


class _JAXPSFModel(_PSFModelBase):
    def __init__(self, reference_image=None, name=None, verbose=False):
        super().__init__(reference_image, name, verbose)

    def optimize(self, data):
        @jax.jit
        def nll(params):
            ll = jnp.sum(jnp.power((self._opt_model(params) - data), 2))
            return ll

        opt = ScipyMinimize(fun=nll)
        params = opt.run(self._last_init).params
        return params

    @property
    def citations(self) -> list:
        return self.citations + ["jax"]


class JAXGaussian2D(_JAXPSFModel):
    def __init__(self, reference_image: Image = None, name=None, verbose=False):
        """Model :code:`Image.epsf` as a 2D Gaussian profile (powered by `JAX`_)

        |read| :code:`Image.epsf`

        |write|

        - :code:`Image.epsf.params`
        - :code:`Image.epsf.model`
        - :code:`Image.epsf.fwhm`
        - :code:`Image.fwhm`

        Parameters
        ----------
        reference_image : Image, optional
            reference image to provided initial parameters, by default None
        name : str, optional
            name of the block, by default None
        verbose : bool, optional
            whether to log fitting info, by default False
        """
        super().__init__(reference_image, name, verbose)

    def model_function(self):
        x, y = self.x, self.y

        @jax.jit
        def model(params):
            dx = x - params["x"]
            dy = y - params["y"]
            sx2 = jnp.square(params["sigma_x"])
            sy2 = jnp.square(params["sigma_y"])
            theta = params["theta"]

            a = (jnp.cos(theta) ** 2) / (2 * sx2) + (jnp.sin(theta) ** 2) / (2 * sy2)
            b = -(jnp.sin(2 * theta)) / (4 * sx2) + (jnp.sin(2 * theta)) / (4 * sy2)
            c = (jnp.sin(theta) ** 2) / (2 * sx2) + (jnp.cos(theta) ** 2) / (2 * sy2)
            psf = params["amplitude"] * jnp.exp(
                -(a * jnp.square(dx) + 2 * b * dx * dy + c * jnp.square(dy))
            )
            return psf + params["background"]

        return model


class JAXMoffat2D(_MoffatFWHM, _JAXPSFModel):
    def __init__(self, reference_image: Image = None, name=None, verbose=False):
        """Model :code:`Image.epsf` as a 2D Moffat profile (powered by `JAX`_)

        |read| :code:`Image.epsf`

        |write|

        - :code:`Image.epsf.params`
        - :code:`Image.epsf.model`
        - :code:`Image.epsf.fwhm`
        - :code:`Image.fwhm`


        Parameters
        ----------
        reference_image : Image, optional
            reference image to provided initial parameters, by default None
        name : str, optional
            name of the block, by default None
        verbose : bool, optional
            whether to log fitting info, by default False
        """
        super().__init__(reference_image, name, verbose)

    def model_function(self):
        x, y = self.x, self.y

        @jax.jit
        def model(params):
            # https://pixinsight.com/doc/tools/DynamicPSF/DynamicPSF.html
            dx_ = x - params["x"]
            dy_ = y - params["y"]
            sx = params["sigma_x"]
            sy = params["sigma_y"]
            theta = params["theta"]
            dx = dx_ * jnp.cos(theta) + dy_ * jnp.sin(theta)
            dy = -dx_ * jnp.sin(theta) + dy_ * jnp.cos(theta)

            return params["background"] + params["amplitude"] / jnp.power(
                1 + jnp.square(dx / sx) + jnp.square(dy / sy), params["beta"]
            )

        return model


class Gaussian2D(_PSFModelBase):
    def __init__(
        self, reference_image: Image = None, name: str = None, verbose: bool = False
    ):
        """Model :code:`Image.epsf` as a 2D Gaussian profile

        |read| :code:`Image.epsf`

        |write|

        - :code:`Image.epsf.params`
        - :code:`Image.epsf.model`
        - :code:`Image.epsf.fwhm`
        - :code:`Image.fwhm`

        Parameters
        ----------
        reference_image : Image, optional
            reference image to provided initial parameters, by default None
        name : str, optional
            name of the block, by default None
        verbose : bool, optional
            whether to log fitting info, by default False
        """
        super().__init__(reference_image, name, verbose)

    def optimize(self, data):
        """
        Optimize model parameters to fit `data`.

        Parameters
        ----------
        data : 2D array
            array to be fitted

        Returns
        -------
        dict
            parameters dictionary with keys: amplitude, x, y, sigma_x, sigma_y, theta, background
        """

        def nll(params):
            ll = np.sum(np.power((self._opt_model(*params) - data), 2))
            return ll

        keys = ["amplitude", "x", "y", "sigma_x", "sigma_y", "theta", "background"]
        p0 = [self._last_init[k] for k in keys]
        w = np.max(data.shape)
        bounds = [
            (0, 1.5),
            (0, w),
            (0, w),
            (0.5, w),
            (0.5, w),
            (-np.pi, np.pi),
            _background_bounds(data),
        ]

        opt = minimize(nll, p0, bounds=bounds).x
        return dict(zip(keys, opt))

    def model_function(self):
        """
        2D Gaussian profile model function.

        Parameters
        ----------
        height : float
            amplitude of the profile
        xo, yo : float
            x and y coordinates of the center of the profile
        sx, sy : float
            standard deviations of the major and minor axes of the profile
        theta : float
            rotation angle of the profile (in radians)
        m : float
            background value

        Returns
        -------
        2D array
            model evaluated at the coordinates of the image
        """

        x, y = self.x, self.y

        def model(height, xo, yo, sx, sy, theta, m):
            dx = x - xo
            dy = y - yo
            a = (np.cos(theta) ** 2) / (2 * sx**2) + (np.sin(theta) ** 2) / (2 * sy**2)
            b = -(np.sin(2 * theta)) / (4 * sx**2) + (np.sin(2 * theta)) / (4 * sy**2)
            c = (np.sin(theta) ** 2) / (2 * sx**2) + (np.cos(theta) ** 2) / (2 * sy**2)
            psf = height * np.exp(-(a * dx**2 + 2 * b * dx * dy + c * dy**2))
            return psf + m

        return model

    @property
    def model(self):
        model = self.model_function()

        def _model(params):
            height = params["amplitude"]
            xo = params["x"]
            yo = params["y"]
            sx = params["sigma_x"]
            sy = params["sigma_y"]
            theta = params["theta"]
            m = params["background"]
            return model(height, xo, yo, sx, sy, theta, m)

        return _model


class Moffat2D(_MoffatFWHM, _PSFModelBase):
    def __init__(self, reference_image: Image = None, name=None, verbose=False):
        """Model :code:`Image.epsf` as a 2D Moffat profile

        |read| :code:`Image.epsf`

        |write|

        - :code:`Image.epsf.params`
        - :code:`Image.epsf.model`
        - :code:`Image.epsf.fwhm`
        - :code:`Image.fwhm`

        Parameters
        ----------
        reference_image : Image, optional
            reference image to provided initial parameters, by default None
        name : str, optional
            name of the block, by default None
        verbose : bool, optional
            whether to log fitting info, by default False
        """
        super().__init__(reference_image, name, verbose)

    def optimize(self, data):
        """
        Optimize model parameters to fit `data`.

        Parameters
        ----------
        data : 2D array
            array to be fitted

        Returns
        -------
        dict
            parameters dictionary with keys: amplitude, x, y, sigma_x, sigma_y, theta, background, beta
        """

        def nll(params):
            ll = np.sum(np.power((self._opt_model(*params) - data), 2))
            return ll

        keys = [
            "amplitude",
            "x",
            "y",
            "sigma_x",
            "sigma_y",
            "theta",
            "background",
            "beta",
        ]
        p0 = [self._last_init[k] for k in keys]
        w = np.max(data.shape)
        bounds = [
            (0, 1.5),
            (0, w),
            (0, w),
            (0.5, w),
            (0.5, w),
            (-np.pi, np.pi),
            _background_bounds(data),
            (1, 8),
        ]

        opt = minimize(nll, p0, bounds=bounds).x
        return dict(zip(keys, opt))

    def model_function(self):
        x, y = self.x, self.y

        def model(height, xo, yo, sx, sy, theta, m, beta):
            # https://pixinsight.com/doc/tools/DynamicPSF/DynamicPSF.html
            dx_ = x - xo
            dy_ = y - yo
            dx = dx_ * np.cos(theta) + dy_ * np.sin(theta)
            dy = -dx_ * np.sin(theta) + dy_ * np.cos(theta)

            return m + height / np.power(1 + (dx / sx) ** 2 + (dy / sy) ** 2, beta)

        return model

    @property
    def model(self):
        model = self.model_function()

        def _model(params):
            height = params["amplitude"]
            xo = params["x"]
            yo = params["y"]
            sx = params["sigma_x"]
            sy = params["sigma_y"]
            theta = params["theta"]
            m = params["background"]
            beta = params["beta"]
            return model(height, xo, yo, sx, sy, theta, m, beta)

        return _model


# TODO: document
class HFD(Block):
    # https://www.focusmax.org/Documents_V4/ITS%20Paper.pdf

    def __init__(self, order=4, **kwargs):
        super().__init__(**kwargs)
        self.sorted_idxs = None
        self.order = order
        self.X_radii_bkg = None

    def initialize(self, image):
        n = image.epsf.shape[0]
        self.x, self.y = np.indices((n, n))
        x = y = n / 2
        self.radii = (np.sqrt((self.x - x) ** 2 + (self.y - y) ** 2)).flatten()
        self.interp_radii = np.linspace(0, np.max(self.radii), 500)
        self.sorted_idxs = np.argsort(self.radii)
        self.sorted_radii = self.radii[self.sorted_idxs]
        self.cum_radii = np.arange(len(self.sorted_radii))
        self.X_radii_bkg = np.array([np.ones_like(self.sorted_radii), self.cum_radii])

    def run(self, image):
        if self.X_radii_bkg is None:
            self.initialize(image)
        psf = image.epsf.data
        psf -= np.percentile(psf, 10)
        pixels = psf.flatten()[self.sorted_idxs]
        cumsum = np.cumsum(pixels)
        bkg_idxs = np.flatnonzero(pixels < np.percentile(pixels, 5))
        # removing background in cumsum
        bkg_X = np.vstack([np.ones_like(bkg_idxs), bkg_idxs])
        w = np.linalg.lstsq(bkg_X.T, cumsum[bkg_idxs], rcond=None)[0]
        cumsum -= w @ self.X_radii_bkg
        cumsum = cumsum - cumsum[0]
        # w = np.linalg.lstsq(self.X_radii, self.sorted_radii)[0]
        fwhm = self.sorted_radii[np.argmin(np.abs(cumsum - np.max(cumsum) / 2))]
        image.fwhm = fwhm

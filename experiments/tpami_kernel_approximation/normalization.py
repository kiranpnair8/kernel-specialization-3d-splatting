"""Verify the 1D full-support kernel moments by improper integration."""

from math import sqrt

from scipy.integrate import quad

from .numerics import BETAS, moments, profile


def verify():
    rows = []
    for convention in ("half_maximum", "second_moment"):
        for requested in (0.0625, 0.25, 1.0):
            for beta in BETAS:
                half_width = requested
                if convention == "second_moment":
                    half_width /= sqrt(moments(beta, 1.0)[1])
                mass, variance = moments(beta, half_width)
                def integrate(power):
                    # Transform to dimensionless coordinates only for quadrature.
                    value, error = quad(
                        lambda u: u**power * profile(u, beta, 1.0), 0, float("inf"),
                        epsabs=1e-12, epsrel=1e-12,
                    )
                    return tuple(2 * half_width**(power + 1) * x for x in (value, error))

                measured_mass, mass_error = integrate(0)
                measured_raw2, raw2_error = integrate(2)
                measured_variance = measured_raw2 / measured_mass
                peak = float(profile(0, beta, half_width))
                half_height = float(profile(half_width, beta, half_width))
                rel = max(abs(measured_mass / mass - 1), abs(measured_variance / variance - 1))
                rows.append(dict(
                    convention=convention, requested_width=requested, beta=beta,
                    half_maximum_width=half_width, second_moment_width=sqrt(variance),
                    peak=peak, value_at_half_maximum_width=half_height, analytical_mass=mass,
                    numerical_mass=measured_mass, mass_quad_abs_error=mass_error,
                    analytical_second_moment=variance, numerical_second_moment=measured_variance,
                    raw_second_moment_quad_abs_error=raw2_error, max_relative_error=rel,
                    passed=rel < 1e-10 and peak == 1 and abs(half_height - 0.5) < 1e-15,
                ))
    return rows

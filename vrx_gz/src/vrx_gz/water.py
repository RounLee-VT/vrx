"""Properties of water near the surface, from temperature [deg C] and salinity [psu]."""

import math


def density(temperature, salinity):
    """[kg/m^3] (UNESCO equation of state, Millero and Poisson 1981)."""
    t, s = temperature, salinity
    fresh = (999.842594 + 6.793952e-2 * t - 9.095290e-3 * t ** 2 + 1.001685e-4 * t ** 3
             - 1.120083e-6 * t ** 4 + 6.536332e-9 * t ** 5)
    a = (8.24493e-1 - 4.0899e-3 * t + 7.6438e-5 * t ** 2 - 8.2467e-7 * t ** 3
         + 5.3875e-9 * t ** 4)
    b = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * t ** 2
    return fresh + a * s + b * s ** 1.5 + 4.8314e-4 * s ** 2


def sound_speed(temperature, salinity):
    """[m/s] (Medwin 1975)."""
    t = temperature
    return (1449.2 + 4.6 * t - 0.055 * t ** 2 + 0.00029 * t ** 3
            + (1.34 - 0.010 * t) * (salinity - 35.0))


def absorption(frequency, temperature, salinity, ph=8.0):
    """Absorption of sound [dB/m] for a frequency in Hz (Ainslie and McColm 1998)."""
    f, t = frequency / 1000.0, temperature
    boric = 0.78 * math.sqrt(salinity / 35.0) * math.exp(t / 26.0)
    magnesium = 42.0 * math.exp(t / 17.0)
    return 0.001 * (
        0.106 * boric * f ** 2 / (boric ** 2 + f ** 2) * math.exp((ph - 8.0) / 0.56)
        + 0.52 * (1.0 + t / 43.0) * salinity / 35.0
        * magnesium * f ** 2 / (magnesium ** 2 + f ** 2)
        + 0.00049 * f ** 2 * math.exp(-t / 27.0))


def surface_slope(wind_speed):
    """Standard deviation of the slope of the water surface in one direction for
    a wind speed [m/s] (Cox and Munk 1954, half of the total variance)."""
    return math.sqrt((0.003 + 0.00512 * wind_speed) / 2.0)

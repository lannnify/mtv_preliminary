"""Add altitude-dependent gravity and speed of sound to the Mars model."""

import numpy as np
import pandas as pd

import atm_values as av
from glenn_model import build_atmosphere_table


# ---------------------------------------------------------------------------
# Mars gravity constants
# ---------------------------------------------------------------------------

MARS_MEAN_RADIUS_M = 3_389_500.0
MARS_SURFACE_GRAVITY_M_S2 = 3.71


# ---------------------------------------------------------------------------
# Gravity and speed-of-sound equations
# ---------------------------------------------------------------------------

def gravity_at_altitude(altitude_m):
    """Return gravitational acceleration in m/s^2 at altitude h.

    The altitude is measured from the reference radius used for surface
    gravity: g(h) = g0 * (R_M / (R_M + h))^2.
    """
    radius_at_altitude = MARS_MEAN_RADIUS_M + altitude_m
    return MARS_SURFACE_GRAVITY_M_S2 * (
        MARS_MEAN_RADIUS_M / radius_at_altitude
    ) ** 2


def speed_of_sound(gamma, temperature_k):
    """Return ideal-gas sound speed in m/s, or NaN if gamma is unavailable.

    a = sqrt(gamma * R_mix * T), with R_mix in J/(kg K) and T in kelvin.
    """
    if pd.isna(gamma) or pd.isna(temperature_k):
        return np.nan

    return np.sqrt(gamma * av.mars_R_mix * temperature_k)


# ---------------------------------------------------------------------------
# Extend the existing Glenn Model dataframe
# ---------------------------------------------------------------------------

def build_extended_atmosphere_table():
    """Return the Glenn table with gravity and speed of sound added."""
    atmosphere_table = build_atmosphere_table()
    gravity_values = []
    sound_speed_values = []

    for _, row in atmosphere_table.iterrows():
        altitude = row["Altitude [m]"]
        temperature_k = row["Temperature [K]"]
        gamma = row["gamma_mixture"]

        gravity_values.append(gravity_at_altitude(altitude))
        sound_speed_values.append(speed_of_sound(gamma, temperature_k))

    atmosphere_table["Gravity [m/s^2]"] = gravity_values
    atmosphere_table["Speed of sound [m/s]"] = sound_speed_values
    atmosphere_table["Speed of sound status"] = np.where(
        atmosphere_table["gamma_mixture"].notna(),
        "valid",
        "gamma unavailable outside Cp fit range",
    )
    return atmosphere_table


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def main():
    """Write the extended atmosphere table to CSV."""
    table = build_extended_atmosphere_table()
    table.to_csv("Mars_Atmosphere_Extended.csv", index=False)
    print("Mars_Atmosphere_Extended.csv written successfully.")


if __name__ == "__main__":
    main()

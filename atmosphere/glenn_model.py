"""Build the Mars atmosphere table and add heat capacities by altitude."""

import numpy as np
import pandas as pd

import atm_values as av


# ---------------------------------------------------------------------------
# Altitude grid and atmosphere equations
# ---------------------------------------------------------------------------

ALTITUDE_MIN_M = -8200
ALTITUDE_MAX_M = 60000
ALTITUDE_STEP_M = 100
ZONE_BOUNDARY_M = 7000


def MarsAtmosphere(altitude):
    """Return temperature in Celsius and pressure in kPa at one altitude."""
    
    if altitude < ALTITUDE_MIN_M or altitude > ALTITUDE_MAX_M:
        raise ValueError("Altitude out of range.")

    if altitude < ZONE_BOUNDARY_M:
        temperature = -31.0 - 0.000998 * altitude
        pressure = 0.699 * np.exp(-0.00009 * altitude)

    else:
        temperature = -23.4 - 0.00222 * altitude
        # NASA's published metric equation uses 0.669 kPa for the upper zone.
        pressure = 0.699 * np.exp(-0.00009 * altitude)

    return temperature, pressure


# ---------------------------------------------------------------------------
# Atmosphere table calculations
# ---------------------------------------------------------------------------

def build_atmosphere_data():
    """Return the Glenn Model dataframe before adding heat capacities."""
    altitude_values = np.arange(
        ALTITUDE_MIN_M,
        ALTITUDE_MAX_M + ALTITUDE_STEP_M,
        ALTITUDE_STEP_M,
    )
    rows = []

    for altitude in altitude_values:
        temperature_c, pressure_kpa = MarsAtmosphere(altitude)
        temperature_k = temperature_c + 273.15
        gas_constant_kj_kg_k = av.mars_R_mix / 1000.0
        density = pressure_kpa / (gas_constant_kj_kg_k * temperature_k)

        if altitude < 0:
            fit_note = "below-surface extrapolation"
        elif altitude < ZONE_BOUNDARY_M:
            fit_note = "published lower-zone range"
        else:
            fit_note = "upper-zone equation; upper altitude limit unspecified"

        row = {
            "Altitude [m]": altitude,
            "Temperature [°C]": temperature_c,
            "Temperature [K]": temperature_k,
            "Pressure [kPa]": pressure_kpa,
            "Density [kg/m^3]": density,
            "Atmosphere zone": "lower" if altitude < ZONE_BOUNDARY_M else "upper",
            "Altitude fit note": fit_note,
        }

        rows.append(row)

    return pd.DataFrame(rows)


def build_atmosphere_table():
    """Return the atmosphere dataframe with heat capacities added by altitude."""
    # Import here to avoid a circular import when heat_capacity.py is run alone.
    from heat_capacity import add_heat_capacities

    atmosphere_table = build_atmosphere_data()
    heat_capacity_table = add_heat_capacities(atmosphere_table)

    # Keep pressure, density, and the other atmosphere fields in the CSV.
    # The heat-capacity table repeats altitude and temperature, so remove
    # those duplicate columns before joining the tables side by side.
    heat_capacity_columns = heat_capacity_table.drop(
        columns=["Altitude [m]", "Temperature [°C]", "Temperature [K]"]
    )
    return pd.concat([atmosphere_table, heat_capacity_columns], axis=1)


# ---------------------------------------------------------------------------
# Atmosphere CSV export
# ---------------------------------------------------------------------------

def main():
    """Write the full atmosphere table, including valid heat capacities."""
    table = build_atmosphere_table()
    table.to_csv("Mars_Atmosphere_with_Cp.csv", index=False)
    print("Mars_Atmosphere_with_Cp.csv written successfully.")


if __name__ == "__main__":
    main()

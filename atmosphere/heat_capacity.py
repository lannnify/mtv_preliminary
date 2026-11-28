"""Calculate and export Cp for the six main gases in the Mars mixture."""

import numpy as np
import pandas as pd

import atm_values as av


# ---------------------------------------------------------------------------
# Polynomial temperature limits
# ---------------------------------------------------------------------------

MIN_TEMPERATURE_K = 200.0
MAX_TEMPERATURE_K = 1000.0


# ---------------------------------------------------------------------------
# NASA polynomial calculation
# ---------------------------------------------------------------------------

def heat_cap(temperature, coefficients, molecular_mass):
    """Return a species' Cp in kJ/(kg K); use NaN outside 200-1000 K.

    This follows the original heat_cap template: calculate Cp/R from the
    seven coefficients, multiply by the gas constant for that species, then
    divide by 1000 to report kJ/(kg K).
    """
    temperature = np.asarray(temperature, dtype=float)
    a1, a2, a3, a4, a5, a6, a7 = coefficients

    cp_over_r = (
        a1 * temperature**-2
        + a2 * temperature**-1
        + a3
        + a4 * temperature
        + a5 * temperature**2
        + a6 * temperature**3
        + a7 * temperature**4
    )

    gas_constant = av.R_uni / molecular_mass
    cp = gas_constant * cp_over_r / 1000.0

    # Do not treat extrapolated polynomial values as valid heat capacities.
    in_range = (temperature >= MIN_TEMPERATURE_K) & (
        temperature <= MAX_TEMPERATURE_K
    )
    return np.where(in_range, cp, np.nan)


# ---------------------------------------------------------------------------
# All species and mixture heat capacities
# ---------------------------------------------------------------------------

def heat_cap_all(temperature):
    """Return Cp for each species plus mixture Cp, Cv, and gamma.

    Each species Cp is mass-specific. Mixture Cp is a mass-fraction-weighted
    average of those values; Cv = Cp - Rmix and gamma = Cp/Cv.
    """
    results = {}
    mixture_cp = 0.0

    for gas, coefficients in av.heat_capacity_coefficients.items():
        cp = heat_cap(
            temperature,
            coefficients,
            av.molar_masses[gas],
        )
        results[f"Cp_{gas} [kJ/(kg K)]"] = cp

        mass_fraction = (
            av.normalized_mole_fractions[gas]
            * av.molar_masses[gas]
            / av.mix_molec_weight
        )
        mixture_cp += mass_fraction * cp

    mixture_cv = mixture_cp - av.mars_R_mix / 1000.0
    results["Cp_mixture [kJ/(kg K)]"] = mixture_cp
    results["Cv_mixture [kJ/(kg K)]"] = mixture_cv
    results["gamma_mixture"] = mixture_cp / mixture_cv
    return results


# ---------------------------------------------------------------------------
# Read temperatures from the Glenn Model dataframe
# ---------------------------------------------------------------------------

def add_heat_capacities(atmosphere_table):
    """Return altitude and temperature rows with heat capacities added.

    The input dataframe must contain the altitude and temperature columns
    produced by glenn_model.build_atmosphere_data(). Each Cp calculation uses
    the Kelvin temperature from that dataframe row.
    """
    rows = []

    for _, atmosphere_row in atmosphere_table.iterrows():
        temperature_k = atmosphere_row["Temperature [K]"]
        cp_values = heat_cap_all(temperature_k)

        row = {
            "Altitude [m]": atmosphere_row["Altitude [m]"],
            "Temperature [°C]": atmosphere_row["Temperature [°C]"],
            "Temperature [K]": temperature_k,
            "NASA Cp valid [200-1000 K]": not np.isnan(
                cp_values["Cp_mixture [kJ/(kg K)]"]
            ),
        }
        for column in cp_values:
            value = cp_values[column]
            # Pandas writes NaN as a blank CSV cell for temperatures outside range.
            row[column] = value
        rows.append(row)

    return pd.DataFrame(rows)


def build_heat_capacity_table():
    """Build a heat-capacity table from the Glenn Model altitude dataframe."""
    # Import here so glenn_model can use this module without a circular import.
    from glenn_model import build_atmosphere_data

    atmosphere_table = build_atmosphere_data()
    return add_heat_capacities(atmosphere_table)


def main():
    """Write altitude-based heat capacities to CSV."""
    table = build_heat_capacity_table()
    table.to_csv("Heat_Capacity_Table.csv", index=False)
    print("Heat_Capacity_Table.csv written successfully.")


if __name__ == "__main__":
    main()

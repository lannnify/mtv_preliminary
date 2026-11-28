"""Constants and NASA heat-capacity coefficients for the Mars gas mixture."""

# ---------------------------------------------------------------------------
# Universal gas constant and atmospheric composition
# ---------------------------------------------------------------------------

R_uni = 8314.462618  # J/(kmol K)

# Supplied mole fractions. Their total is 0.9985, so normalize before use.
comp_co2 = 0.9532
comp_n2 = 0.027
comp_ar = 0.016
comp_o2 = 0.0013
comp_co = 0.0007
comp_h2o = 0.0003

mole_fractions = {
    "CO2": comp_co2,
    "N2": comp_n2,
    "Ar": comp_ar,
    "O2": comp_o2,
    "CO": comp_co,
    "H2O": comp_h2o,
}

fraction_total = sum(mole_fractions.values())

normalized_mole_fractions = {}
for gas in mole_fractions:
    normalized_mole_fractions[gas] = mole_fractions[gas] / fraction_total


# ---------------------------------------------------------------------------
# Molecular masses and gas constants
# ---------------------------------------------------------------------------

# Molar masses are in g/mol. The numerical values also work as kg/kmol.
mm_co2 = 44.01
mm_n2 = 28.02
mm_ar = 39.948
mm_o2 = 32.00
mm_co = 28.01
mm_h2o = 18.015

molar_masses = {
    "CO2": mm_co2,
    "N2": mm_n2,
    "Ar": mm_ar,
    "O2": mm_o2,
    "CO": mm_co,
    "H2O": mm_h2o,
}

gas_constants = {}
for gas in molar_masses:
    gas_constants[gas] = R_uni / molar_masses[gas]

# Mixture values used for density and mixture heat capacities.
mix_molec_weight = 0.0
for gas in molar_masses:
    mix_molec_weight += normalized_mole_fractions[gas] * molar_masses[gas]
mars_R_mix = R_uni / mix_molec_weight  # J/(kg K)

print(mars_R_mix)

# ---------------------------------------------------------------------------
# NASA seven-coefficient heat-capacity polynomials
#
# Coefficients are ordered a1 through a7 and apply from 200 K to 1000 K.
# ---------------------------------------------------------------------------

co2_coefficients = [
    4.943650540e4, -6.264116010e2, 5.301725240, 2.503813816e-3,
    -2.127308728e-7, -7.689988780e-10, 2.849677801e-13,
]
n2_coefficients = [
    2.210371497e4, -3.818461820e2, 6.082738360, -8.530914410e-3,
    1.384646189e-5, -9.625793620e-9, 2.519705809e-12,
]
ar_coefficients = [0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0]
o2_coefficients = [
    -3.425563420e4, 4.847000970e2, 1.119010961, 4.293889240e-3,
    -6.836300520e-7, -2.023372700e-9, 1.039040018e-12,
]
co_coefficients = [
    1.489045326e4, -2.922285939e2, 5.724527170, -8.176235030e-3,
    1.456903469e-5, -1.087746302e-8, 3.027941827e-12,
]
h2o_coefficients = [
    -3.947960830e4, 5.755731020e2, 0.931782653, 7.222712860e-3,
    -7.342557370e-6, 4.955043490e-9, -1.336933246e-12,
]

heat_capacity_coefficients = {
    "CO2": co2_coefficients,
    "N2": n2_coefficients,
    "Ar": ar_coefficients,
    "O2": o2_coefficients,
    "CO": co_coefficients,
    "H2O": h2o_coefficients,
}

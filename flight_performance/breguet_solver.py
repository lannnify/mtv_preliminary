from dataclasses import dataclass
import math

# Establish parameters that can be solved for using the respective Breguet Range equations. 

@dataclass(frozen = True)
class BreguetResult:

    initial_mass: float
    final_mass: float
    propellant_mass: float
    mass_fraction: float
    acheived_range: float

    characteristic_exponent: float


# For piston-prop aircraft:

def breguet_prop(
        initial_mass: float,
        final_mass: float,
        prop_eff: float, 
        sfc: float, 
        l_d: float,
        grav: float
) -> BreguetResult:

    # Boundary conditions
    if initial_mass <= 0 or not math.isfinite(initial_mass):
        raise ValueError("Initial cruise mass must be positive and finite.")

    if not all(math.isfinite(x) for x in (range, prop_eff, sfc, l_d, grav)):
        raise ValueError("Breguet Range inputs must be finite.")

    if range < 0 or not 0 < prop_eff <= 1 or sfc < 0 or l_d <= 0 or grav <= 0: 
        raise ValueError("Invalid Breguet Range input domains")

    exponent = range * grav * sfc / (prop_eff * l_d)
    if exponent > 700: 
        raise ValueError("Extreme mission propellant fraction; essentially zero remaining mass.")

    fraction = math.exp(-exponent)
    mass_consumed = -initial_mass * math.expm1(-exponent)

    final_mass = initial_mass - mass_consumed

    return BreguetResult(initial_mass, final_mass, mass_consumed, fraction, range, exponent)
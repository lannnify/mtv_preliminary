from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BreguetResult:

    initial_mass: float
    final_mass: float
    propellant_mass: float
    mass_fraction: float
    achieved_range: float 
    characeristic_exponent: float 

def breguet_cruise(
        initial_mass: float,
        range: float, 
        prop_eff: float,
        sfc: float, 
        l_d: float, 
        grav: float
) -> BreguetResult:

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

# Breguet Range Equation as applied to propeller aircraft. 
def range_rocket(
        initial_mass: float,
        final_mass: float, 
        prop_eff: float,
        sfc: float, 
        l_d: float, 
        grav: float
) -> BreguetResult:

    if not all(math.isfinite(x) for x in (initial_mass, final_mass, prop_eff, sfc, l_d, grav)):
        raise ValueError("All Breguet Range inputs must be finite.")

    if initial_mass <= 0 or final_mass <= 0 or final_mass > initial_mass: 
        raise ValueError("Final mass must be psotive but less than the initial masss.")

    if not 0 < prop_eff <=1 or l_d <= 0 or grav <= 0 or sfc < 0: 
        raise ValueError("Invalid Breguet Range parameters. ")

    if initial_mass == final_mass: 
        return 0.0

    if sfc == 0: 
        raise ValueError("Cannot infer range from usage of propellant when the SFC = 0.")

    return prop_eff * l_d / (grav * sfc) * math.log(initial_mass / final_mass)

# Breguet Range Equation as applied to rocket-powered aircraft (theoretical). 
def range_rocket(
        initial_mass: float,
        final_mass: float, 
        velocity: float,
        spec_imp: float, 
        l_d: float,
        grav: float,
        grav_ref: float
) -> BreguetResult: 

       if not all(math.isfinite(x) for x in (initial_mass, final_mass, velocity, spec_imp, l_d, grav)):
            raise ValueError("All Breguet Range inputs must be finite.")
       
       if initial_mass <= 0 or final_mass <= 0 or final_mass > initial_mass: 
            raise ValueError("Final mass must be psotive but less than the initial masss.")
       
       if grav <= 0:
            raise ValueError("Invalid Breguet Range parameters. ")
       
       if initial_mass == final_mass: 
            return 0.0
       
       if spec_imp == 0: 
            raise ValueError("Cannot infer range from usage of propellant when the rocket's specific impulse is 0.")

       return velocity * grav_ref * l_d / (grav * spec_imp) * math.log(initial_mass / final_mass)

    

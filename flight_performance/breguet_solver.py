from dataclasses import dataclass
import math

# Four functions are found here: two for propeller aircraft, and two for rocket-powered aircraft. 
# Propeller aircraft functions are kept to provide a baseline for comparisons. 


@dataclass(frozen=True)
class BreguetResult:

    initial_mass: float
    final_mass: float
    propellant_mass: float
    mass_fraction: float
    requested_range: float 
    characteristic_exponent: float 


# Calculates the amount of propellant required to complete a specified cruise distance. Applicable to propeller aircraft. 
def breguet_cruise_propeller(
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
    final_mass = initial_mass * fraction

    mass_consumed = -initial_mass * math.expm1(-exponent)

    return BreguetResult(initial_mass, final_mass, mass_consumed, fraction, range, exponent)


# Breguet Range Equation as applied to propeller aircraft. 
def range_propeller(
        initial_mass: float,
        final_mass: float, 
        prop_eff: float,
        sfc: float, 
        l_d: float, 
        grav: float
) -> float:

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


# Calculates the amount of propellant required to complete a specified cruise distance. Applicable to rocket-powered aircraft. 
def breguet_cruise_rocket(
        initial_mass: float,
        range: float, 
        velocity: float, 
        spec_imp: float,
        l_d: float, 
        grav: float,
        grav_ref: float
) -> BreguetResult:

    if initial_mass <= 0 or not math.isfinite(initial_mass):
        raise ValueError("Initial cruise mass must be positive and finite.")

    if not all(math.isfinite(x) for x in (range, velocity, spec_imp, l_d, grav, grav_ref)):
        raise ValueError("Breguet Range inputs must be finite.")

    if range < 0 or velocity <=0 or spec_imp <= 0 or l_d <= 0 or grav <= 0 or grav_ref <= 0: 
        raise ValueError("Invalid Breguet Range input domains")

    exponent = range * grav / (velocity * spec_imp * grav_ref * l_d)
    if exponent > 700: 
        raise ValueError("Extreme mission propellant fraction; essentially zero remaining mass.")

    fraction = math.exp(-exponent)
    final_mass = initial_mass * fraction

    mass_consumed = -initial_mass * math.expm1(-exponent)

    return BreguetResult(initial_mass, final_mass, mass_consumed, fraction, range, exponent)


# Breguet Range Equation as applied to rocket-powered aircraft (theoretical). 
def range_rocket(
        initial_mass: float,
        final_mass: float, 
        velocity: float,
        spec_imp: float, 
        l_d: float,
        grav: float,
        grav_ref: float
) -> float: 

       if not all(math.isfinite(x) for x in (initial_mass, final_mass, velocity, spec_imp, l_d, grav, grav_ref)):
            raise ValueError("All Breguet Range inputs must be finite.")
       
       if initial_mass <= 0 or final_mass <= 0 or final_mass > initial_mass: 
            raise ValueError("Final mass must be postive but less than the initial masss.")
       
       if velocity <= 0 or spec_imp <= 0 or l_d <= 0 or grav <= 0 or grav_ref <= 0:
            raise ValueError("Invalid Breguet Range parameters. ")
       
       if initial_mass == final_mass: 
            return 0.0
       
       return (velocity * spec_imp * grav_ref * l_d) / (grav) * math.log(initial_mass / final_mass)

    

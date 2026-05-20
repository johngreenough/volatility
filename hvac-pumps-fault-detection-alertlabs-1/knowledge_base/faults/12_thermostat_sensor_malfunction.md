---
fault: "Thermostat or temperature sensor malfunction"
severity: low
typical_lead_time_days: 1-30
symptoms_features:
  - supplyAirTemp_max_high
  - supplyAirTemp_max_low
  - compressorRunTime_max_high
  - compressorRunTime_max_low
  - indoorTemp_deviation_high
tools_required:
  - Digital thermometer (0.1°F resolution)
  - Multimeter (resistance mode for NTC/PTC sensors)
  - Manufacturer thermistor characteristic chart
  - Replacement thermistor or thermostat
  - Small screwdriver set for terminal connections
related_faults:
  - "Control system wiring fault"
  - "Indoor blower motor failure or degradation"
---

# Description
A malfunctioning thermostat or temperature sensor sends incorrect signals
to the control system, causing the unit to overcool, overheat, short-cycle,
or fail to start. The HVAC Controls O&M manual emphasizes the "Z to A"
troubleshooting approach: start at the controlled output (is the unit
actually heating or cooling?) and work backward through the controlled
device, controller, and finally the sensor. Many "thermostat complaints"
from occupants are actually HVAC system problems rather than sensor
problems. On Daikin units, error C4 (indoor heat exchanger thermistor)
and C9 (room temperature thermistor) indicate sensor faults diagnosed
by out-of-range resistance readings.

# Sensor signature
- **indoorTemp reads significantly different from actual room
  temperature** (verified with a test thermometer).
- **System short-cycling** — the controller rapidly starts and stops
  because the sensor is bouncing or reading erratically.
- **System running continuously** with no satisfaction — sensor reading
  is stuck at a value that keeps calling for heating or cooling.
- **No clear refrigerant or airflow anomaly** — pressures, current, and
  airflow are normal for the operating mode, but the space is not
  maintaining setpoint.

# Common causes
- Thermostat located in direct sunlight, near a supply register, on
  an exterior wall, or near a heat source (poor location, not a
  component failure).
- Dirty or corroded thermostat contacts (electromechanical models).
- Dead batteries (wireless or battery-powered thermostats).
- NTC/PTC thermistor drift from age or moisture exposure.
- Broken thermistor lead wire or loose connector (Daikin C4/C9).
- Miscalibrated or improperly programmed digital thermostat.

# Diagnostic steps
1. **Z to A approach**: First verify the system output — is the unit
   actually producing heating or cooling? If yes, the problem may be
   capacity-related, not sensor-related.
2. Compare the thermostat/sensor reading to an independent digital
   thermometer placed at the sensor location. A discrepancy > 2°F
   indicates a sensor problem.
3. For NTC thermistors (Daikin): disconnect the thermistor and measure
   resistance. Compare to the manufacturer's characteristic chart for
   the current ambient temperature. Out-of-range = faulty sensor.
4. Check wiring connections at the thermostat and at the air handler
   terminal board for loose or corroded terminals.
5. For programmable thermostats: verify the schedule, mode settings,
   and that the system switch (heat/cool/auto) matches the expected
   operation.
6. Check the thermostat location — if it's in a problematic spot
   (sunlight, drafty area, above a heat source), relocation may be
   needed rather than replacement.

# Common fix
Replace the faulty thermistor or thermostat. For Daikin NTC thermistors,
use the matched part number — generic NTC sensors will have the wrong
characteristic curve. For conventional thermostats, verify the wiring
(R, G, Y, W, C) matches the system configuration. After replacement,
verify the new sensor reads within 1°F of a reference thermometer.

# Estimated repair time
0.5–1 hour for thermostat or thermistor replacement. May take longer
if the problem is actually a system capacity issue misdiagnosed as a
sensor fault.

# What to check first
Compare the thermostat/sensor reading to an independent thermometer.
If they agree and the occupant is still uncomfortable, the problem is
elsewhere in the system — not the sensor.

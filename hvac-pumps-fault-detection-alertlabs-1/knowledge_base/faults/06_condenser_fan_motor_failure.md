---
fault: "Condenser fan motor failure"
severity: high
typical_lead_time_days: 1-14
symptoms_features:
  - liquidLinePressure_max_high
  - liquidLineTemp_max_high
  - outdoorUnitPower_max_high
  - electricCurrent_max_high
  - actualCondenserFanRPM_max_low
  - ambientTemp_max_high
tools_required:
  - Multimeter (AC/DC voltage, resistance, capacitance)
  - Clamp meter (true-RMS)
  - Replacement condenser fan motor (matched HP, RPM, rotation, shaft)
  - Replacement run capacitor (if applicable)
  - Insulated screwdriver set
  - Socket and wrench set for fan mounting hardware
related_faults:
  - "Dirty / restricted condenser coil"
  - "Capacitor degradation"
  - "High pressure control trip"
---

# Description
The condenser fan moves outdoor air across the condenser coil to reject
heat. When the fan motor fails — whether from bearing seizure, winding
short, capacitor failure, or control board fault — condenser airflow drops
to zero and high-side pressure spikes rapidly. The compressor works against
an extreme pressure differential and will trip on high-pressure safety or
thermal overload within minutes. On Daikin inverter units, a DC fan lock
(error E7) is triggered when the outdoor fan motor position signal is lost.

# Sensor signature
- **liquidLinePressure rapidly elevated** — heat cannot be rejected.
- **liquidLineTemp elevated** in proportion.
- **electricCurrent spikes** as the compressor works against high head
  pressure, then drops to zero when high-pressure safety trips.
- **actualCondenserFanRPM at zero or erratic** — direct confirmation.
- **outdoorUnitPower elevated** briefly before safety trip.

The onset is typically sudden rather than gradual (contrast with dirty
condenser coil which degrades over weeks).

# Common causes
- Bearing seizure from age, moisture ingress, or loss of lubrication.
- Winding short or open circuit from heat cycling and insulation
  breakdown.
- Run capacitor failure (see capacitor degradation fault).
- Contactor or relay failure on conventional units.
- PCB failure on inverter-driven outdoor fan motors (Daikin E7).
- Physical obstruction — debris, animal nesting, or ice (heat pump
  defrost failure) preventing blade rotation.

# Diagnostic steps
1. Visually confirm the condenser fan is not spinning during a cooling
   call. Check for physical obstructions — sticks, nesting material,
   ice buildup.
2. De-energize and attempt to spin the fan blade by hand. If it does
   not spin freely, bearings are seized — motor replacement required.
3. If the blade spins freely, check the run capacitor with a multimeter
   in μF mode. Replace if more than ±6% off rating.
4. Measure voltage at the motor leads during a cooling call. If voltage
   is present but motor does not run, the motor winding is faulty.
5. If no voltage at motor leads, trace back to the contactor/relay or
   control board.
6. On Daikin units with error E7: check the position sensor signal and
   DC fan motor connector. Verify the outdoor unit PCB output voltages.

# Common fix
Replace the condenser fan motor with a matched unit (HP, RPM, rotation
direction, shaft diameter, and mounting pattern). Replace the run
capacitor at the same time if the motor uses one. Verify correct rotation
after wiring. On Daikin inverter units, if the motor and position sensor
test good, replace the outdoor unit PCB.

# Estimated repair time
1–3 hours including diagnosis, motor replacement, and verification.

# What to check first
Attempt to spin the blade by hand and check the run capacitor — these
two checks isolate the cause in under 5 minutes.

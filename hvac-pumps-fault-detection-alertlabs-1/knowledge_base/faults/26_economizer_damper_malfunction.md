---
fault: "Economizer / outdoor air damper malfunction"
severity: medium
typical_lead_time_days: 1-30
symptoms_features:
  - mixedAirTemp_max_low
  - mixedAirTemp_max_high
  - supplyAirTemp_max_low
  - supplyAirTemp_max_high
  - energyConsumption_max_high
  - indoorTemp_deviation_high
tools_required:
  - Digital thermometer (0.1°F resolution)
  - Manometer or static pressure gauge
  - Multimeter (for actuator voltage checks)
  - Pneumatic test gauge (for pneumatic actuators)
  - Lubricant for damper bearings and linkage
  - Replacement damper actuator (if failed)
related_faults:
  - "Evaporator coil freeze-up"
  - "Thermostat or temperature sensor malfunction"
  - "Ductwork air leakage or insulation failure"
---

# Description
The economizer cycle uses outdoor air for free cooling when conditions
permit, and limits outdoor air to minimum ventilation when mechanical
cooling is needed. When economizer controls malfunction, the system may
introduce too much cold outdoor air (causing coil freezeups or
overcooling) or too little (wasting energy on mechanical cooling when
free cooling is available). The HVAC Controls O&M manual identifies
economizer cycle malfunction as one of the most commonly encountered
control problems, noting it can cause sudden introduction of large
quantities of outside air and result in freeze-up of chilled and heated
water coils before safety controls can respond.

# Sensor signature
**Damper stuck open (too much outdoor air):**
- **mixedAirTemp much lower than expected** during cold weather.
- **supplyAirTemp drops** — overcooling or coil freezing.
- **Coil freeze-up** may occur in the air handler.
- **Heating energy consumption spikes** as the heating system fights
  to warm excessive cold outdoor air.

**Damper stuck closed (no economizer):**
- **mixedAirTemp equals return air temp** — no outdoor air mixing.
- **Mechanical cooling runs when outdoor conditions would allow free
  cooling** — wasted energy.
- **Indoor air quality degrades** — insufficient ventilation.

**Damper hunting (unstable control):**
- **mixedAirTemp oscillates** rapidly.
- **Supply air temperature swings** causing occupant complaints.
- **Pneumatic branch line pressure varies >1 psi** on short intervals.

# Common causes
- Damper actuator failure (seized motor, failed spring return).
- Damper linkage disconnected, bent, or corroded.
- Mixed air temperature sensor out of calibration or poorly located
  (stratified air reading).
- Minimum position relay set incorrectly.
- Pneumatic control air supply failure (compressor down, air line
  leak, desiccant exhausted).
- Controller throttling range set too narrow, causing hunting.
- Damper blades bent or binding — will not close within 1/8" of
  fully shut.

# Diagnostic steps
1. With the system off, inspect all dampers for proper close-off.
   Blades should close within 1/8" of fully shut.
2. Verify damper action through full stroke — return air damper
   should open to about 60% at full travel.
3. Measure mixed air temperature with a digital thermometer at the
   sensor location. Temperature should not vary more than 2–3°F;
   pneumatic branch line pressure should be stable within 1 psi.
4. Calculate actual outdoor air percentage using the air mixture
   formula: %OA = (T_return - T_mixed) / (T_return - T_outdoor) × 100.
   Compare to the desired ventilation rate.
5. Check the minimum position relay setting — it should open the
   outdoor air damper to minimum position without repositioning
   return and relief dampers.
6. For pneumatic systems: check main air supply pressure, verify
   the air compressor is running, check for line leaks.
7. For electric/electronic actuators: measure voltage at the actuator
   during a control signal change. If voltage changes but the actuator
   doesn't move, the actuator is failed.

# Common fix
Lubricate damper bearings and linkage, tighten loose connections, and
verify full stroke operation. Recalibrate or relocate the mixed air
sensor if readings are inconsistent. Adjust the controller throttling
range in 25% increments until stable operation is achieved. Replace
failed actuators. For pneumatic systems, repair air leaks and verify
compressor operation. After adjustment, re-verify the outdoor air
percentage using the air mixture formula.

# Estimated repair time
1–3 hours for damper adjustment, lubrication, and control recalibration.
2–4 hours if actuator replacement or sensor relocation is required.

# What to check first
Damper blade position with the system off — can you see daylight through
a damper that should be closed? If so, the problem is mechanical
(binding, disconnected linkage, or failed actuator), not the controls.

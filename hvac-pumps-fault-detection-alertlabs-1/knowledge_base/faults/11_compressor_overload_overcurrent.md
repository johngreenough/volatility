---
fault: "Compressor electrical overload / overcurrent trip"
severity: high
typical_lead_time_days: 0-7
symptoms_features:
  - electricCurrent_max_high
  - outdoorUnitPower_max_high
  - compressorDischargeTemp_max_high
  - liquidLinePressure_max_high
  - compressorRunTime_max_low
tools_required:
  - Clamp meter (true-RMS)
  - Multimeter (resistance, insulation)
  - Megger / insulation resistance tester (500V DC)
  - Refrigerant gauge manifold
  - Replacement contactor (if pitted)
  - Hard-start kit (potential relay + start capacitor)
related_faults:
  - "Compressor mechanical wear"
  - "Capacitor degradation"
  - "Dirty / restricted condenser coil"
  - "Refrigerant overcharge"
---

# Description
The compressor trips on its internal overload protector or the system's
overcurrent protection fires. This can result from an electrical fault
(winding short, ground fault, voltage imbalance) or from a mechanical
condition that drives current above the rated load amperage (high head
pressure, liquid slugging, seized bearing). On Daikin inverter units,
error E5 indicates OL (overload) activation and error E8 indicates input
overcurrent detection — both halt the compressor to prevent winding
damage. The compressor may short-cycle or refuse to restart until the
overload cools.

# Sensor signature
- **electricCurrent exceeds rated load amperage (RLA)** — the defining
  condition.
- **outdoorUnitPower elevated** before trip.
- **compressorDischargeTemp elevated** — high current = high winding
  temperature.
- **compressorRunTime very short** — trips within seconds to minutes
  of starting.
- If the cause is high head pressure: **liquidLinePressure elevated**.
- If the cause is a ground fault: megger reading below 1 MΩ.

# Common causes
- High head pressure from dirty condenser, failed condenser fan, or
  overcharge (compressor works harder).
- Weak run capacitor reducing phase shift torque (see capacitor
  degradation).
- Low supply voltage causing the motor to draw more current to produce
  rated power.
- Winding-to-winding short reducing impedance.
- Winding-to-ground fault from insulation breakdown (moisture, acid,
  age).
- Pitted contactor contacts causing single-phasing on three-phase units.
- Mechanical seizure (bearing wear, liquid slugging).
- On Daikin inverter units: IPM (Intelligent Power Module) degradation
  on the outdoor PCB.

# Diagnostic steps
1. Measure supply voltage at the disconnect — must be within ±10% of
   nameplate. Check for voltage imbalance between phases (3-phase).
2. Measure running current and compare to RLA on the nameplate. Current
   >110% RLA confirms overload.
3. Check the run capacitor μF value.
4. Megger the compressor windings: line-to-line (each pair) and
   line-to-ground. Acceptable line-to-ground is ≥1 MΩ; below 500 kΩ
   indicates insulation failure.
5. Inspect the contactor — pitted contacts cause resistance heating and
   voltage drop.
6. If electrical tests pass, investigate mechanical causes: check head
   pressure, condenser airflow, and refrigerant charge.
7. On Daikin units: check for E5 or E8 error codes. For E8, verify
   the CT (current transformer) sensor is functioning before condemning
   the compressor.

# Common fix
Address the root cause: clean condenser, replace capacitor, repair
voltage supply, replace contactor. If windings test shorted or grounded,
the compressor must be replaced (see compressor mechanical wear). For
hard-start conditions on aging compressors, a hard-start kit (start
capacitor + potential relay) can extend service life by reducing locked
rotor amperage.

# Estimated repair time
0.5–2 hours for electrical root causes (capacitor, contactor, voltage).
4–8 hours if compressor replacement is required.

# What to check first
Supply voltage and run capacitor — the two cheapest, most common causes
of overcurrent trips. Both can be checked in under 5 minutes.

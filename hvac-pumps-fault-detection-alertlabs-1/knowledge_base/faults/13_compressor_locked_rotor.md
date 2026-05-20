---
fault: "Compressor locked rotor / failure to start"
severity: critical
typical_lead_time_days: 0-3
symptoms_features:
  - electricCurrent_max_high
  - compressorRunTime_max_low
  - vaporLinePressure_max_high
  - liquidLinePressure_max_high
  - outdoorUnitPower_max_high
tools_required:
  - Clamp meter (true-RMS)
  - Multimeter (resistance, capacitance)
  - Megger / insulation resistance tester (500V DC)
  - Hard-start kit (5-2-1 compressor saver or equivalent)
  - Refrigerant gauge manifold
  - Replacement contactor
  - Replacement run capacitor
related_faults:
  - "Compressor mechanical wear"
  - "Capacitor degradation"
  - "Compressor electrical overload / overcurrent trip"
---

# Description
The compressor fails to start and draws locked rotor amperage (LRA),
which is typically 4–6× the running load amperage. The overload protector
or circuit breaker trips within seconds. On Daikin inverter units, error
E6 (compressor lock) is triggered when the compressor fails to establish
rotation within the startup window. A locked rotor can result from
mechanical seizure, electrical failure, high system pressure equalization
failure, or insufficient starting torque from a degraded capacitor.

# Sensor signature
- **electricCurrent spikes to LRA** (4–6× RLA) for a few seconds,
  then drops to zero as the overload trips.
- **compressorRunTime essentially zero** — never reaches steady state.
- **vaporLinePressure and liquidLinePressure may both be elevated**
  if pressures have not equalized from the previous run.
- After repeated failed starts, the overload protector may remain
  open for 30–60 minutes (manual reset or auto-reset, depending on
  the unit).

# Common causes
- Mechanical seizure: bearing failure, scroll damage, or foreign object
  in the compression chamber.
- High starting pressure differential: system pressures have not
  equalized during the off cycle (failed check valve, short cycle timer
  bypassed).
- Weak or failed run capacitor reducing starting torque.
- Low voltage at the compressor terminals (undersized wiring, long runs,
  voltage drop under load).
- Failed contactor (pitted or welded contacts).
- Winding failure (open winding, shorted turns).
- On Daikin inverter units: IPM (power module) failure, position sensor
  fault, or DC bus voltage anomaly.

# Diagnostic steps
1. Check for locked rotor current on the next start attempt with a
   clamp meter set to record peak/inrush current.
2. De-energize and check compressor winding resistance (terminal to
   terminal: C-S, C-R, S-R). Open reading = broken winding.
   Abnormally low reading = shorted turns.
3. Megger line-to-ground. Below 500 kΩ = insulation failure.
4. Check the run capacitor μF value.
5. Measure voltage at the contactor load side during a start attempt.
   Voltage dropping more than 10% indicates a supply problem.
6. Check system pressures — if high-side and low-side have not
   equalized (differential >50 psi), the compressor may be trying to
   start against a pressure load. Wait for equalization or verify the
   time delay relay is functioning.
7. If electrical tests pass and pressures are equalized, attempt a
   start with a hard-start kit. If the compressor starts and runs
   normally with the kit, install it permanently — the compressor is
   aging but not yet failed.
8. If the compressor will not start even with a hard-start kit and all
   electrical checks pass, the compressor is mechanically seized.

# Common fix
Install a hard-start kit if the compressor is electrically sound but
struggling to overcome starting inertia (common on aging units). Replace
the run capacitor and contactor as preventive measures. If the
compressor is mechanically seized or has a winding fault, replacement
is required (see compressor mechanical wear).

# Estimated repair time
0.5–1 hour for hard-start kit installation. 4–8 hours for compressor
replacement.

# What to check first
Run capacitor and supply voltage — the two most common causes of
inadequate starting torque. A $15 capacitor or a voltage correction can
save a $2,000+ compressor replacement.

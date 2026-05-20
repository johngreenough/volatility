---
fault: "Indoor blower motor failure or degradation"
severity: high
typical_lead_time_days: 1-14
symptoms_features:
  - airflowRate_max_low
  - supplyAirTemp_max_low
  - indoorCoilTemp_min_low
  - electricCurrent_max_low
  - indoorFanRPM_max_low
tools_required:
  - Multimeter (AC/DC voltage, resistance, capacitance)
  - Clamp meter (true-RMS)
  - Anemometer or static pressure manometer
  - Replacement blower motor (matched HP, RPM, rotation, mount)
  - Replacement run capacitor (PSC motors)
  - Allen key and socket set for blower wheel removal
  - Blower wheel puller (if press-fit)
related_faults:
  - "Evaporator coil freeze-up"
  - "Capacitor degradation"
  - "Dirty / restricted evaporator coil"
---

# Description
The indoor blower circulates conditioned air through the ductwork. When
the blower motor slows or stops — from bearing wear, winding failure,
capacitor degradation, or control fault — airflow drops and the evaporator
coil temperature plummets, often triggering freeze-up protection. On
Daikin FTXS units with DC motors, error A6 fires when the detected
rotation speed falls below 50% of the target. On FDXS units with AC
motors, the same error code applies but the diagnostic path differs
(voltage checks at the motor terminal rather than Hall IC signals).

# Sensor signature
- **airflowRate reduced or zero** — the defining symptom.
- **indoorCoilTemp drops rapidly** as heat absorption without airflow
  drives the coil toward freezing.
- **supplyAirTemp may read anomalously low** — air barely moving over
  the cold coil.
- **electricCurrent drops** — compressor unloads as suction pressure
  falls.
- **indoorFanRPM below target or zero**.

# Common causes
- Bearing seizure from age (10–15 year service life typical).
- Run capacitor degradation (PSC motors — see capacitor degradation).
- Dirty squirrel cage wheel causing imbalance and motor overload.
- Winding short or open circuit.
- Failed motor control board or PCB (ECM / DC motors).
- Physical obstruction in the blower housing.

# Diagnostic steps
1. Listen at the air handler — no sound or a humming without rotation
   indicates a locked rotor or failed start.
2. De-energize and open the blower compartment. Spin the blower wheel
   by hand — it should rotate freely and smoothly.
3. Inspect the blower wheel for heavy dirt buildup. A caked wheel can
   overload the motor.
4. For PSC motors: check the run capacitor (μF mode). Replace if out
   of spec.
5. Measure voltage at the motor leads during a cooling call. If voltage
   is present but no rotation, the motor is faulty.
6. For ECM / DC motors (Daikin FTXS): check for 310–340 VDC power
   supply, 15 VDC control voltage, and 1–5 VDC rotation command at
   the motor connector. If all present, replace the motor. If missing,
   replace the indoor unit PCB.
7. For AC motors (Daikin FDXS): check Hall IC output — if no output
   with motor running, replace motor. If output present, suspect PCB.

# Common fix
Clean the blower wheel and replace the run capacitor (PSC motors) as
first steps — this resolves many "motor failure" calls without motor
replacement. If the motor is confirmed failed, replace with a matched
unit. On ECM / DC motor systems, verify the PCB outputs before
condemning the motor — PCB failure is equally common.

# Estimated repair time
0.5–1 hour for blower wheel cleaning and capacitor swap. 2–4 hours for
motor replacement (includes pulling the blower assembly, transferring
the wheel, and reassembly).

# What to check first
Spin the blower wheel by hand and check the run capacitor. A dirty
wheel or weak capacitor is cheaper and faster to fix than a motor swap.

---
fault: "Heat pump defrost system failure"
severity: medium
typical_lead_time_days: 1-14
symptoms_features:
  - outdoorCoilTemp_min_low
  - heatingCapacity_max_low
  - liquidLinePressure_max_low
  - vaporLinePressure_max_low
  - defrostCycleFrequency_max_high
tools_required:
  - Digital thermometer with pipe clamp probes
  - Refrigerant gauge manifold
  - Multimeter (to check defrost board, sensors, and reversing valve solenoid)
  - Replacement defrost control board or timer
  - Replacement outdoor coil thermistor
related_faults:
  - "Reversing valve internal bypass"
  - "Condenser fan motor failure"
  - "Low refrigerant charge / slow leak"
---

# Description
Heat pumps accumulate frost and ice on the outdoor coil during heating
mode, particularly in cold, humid conditions. The defrost system —
controlled by time-temperature logic or demand defrost algorithms —
periodically reverses the refrigerant cycle to melt accumulated ice.
When the defrost system fails, ice builds up continuously until the
outdoor coil is completely blocked, reducing heating capacity to near
zero. On Daikin inverter units, defrost is controlled by monitoring the
outdoor heat exchanger thermistor; the system initiates defrost based on
accumulated operating time and coil temperature thresholds, and
terminates when the coil temperature rises above a set point.

# Sensor signature
- **outdoorCoilTemp persistently below 32°F** during heating operation
  without defrost initiation.
- **heatingCapacity declining** as ice coverage increases.
- **vaporLinePressure and liquidLinePressure both dropping** — ice
  insulates the outdoor coil, reducing heat absorption.
- **defrostCycleFrequency either zero** (defrost never initiates) or
  **excessively high** (defrost terminates prematurely and ice re-forms
  immediately).

# Common causes
- Failed defrost control board or timer.
- Faulty outdoor coil temperature sensor reading warmer than actual
  (defrost never triggers because the board thinks the coil is warm).
- Reversing valve solenoid coil failure (valve won't switch to defrost
  mode).
- Reversing valve mechanically stuck (won't shift despite energized
  solenoid).
- Outdoor fan motor running during defrost (should be off — fan
  running during defrost cools the coil and prevents ice melting).
- Low refrigerant charge (insufficient hot gas to melt ice during
  defrost).

# Diagnostic steps
1. Observe the outdoor unit during heating operation. Some frost is
   normal; thick, persistent ice coverage across the entire coil is
   abnormal.
2. Check the defrost cycle timing — most units defrost at intervals
   of 30–90 minutes. If the unit has not defrosted in 90+ minutes
   of continuous heating, the defrost system has failed.
3. Initiate a manual defrost (if the control board allows) to verify
   the reversing valve and hot gas flow can clear the ice.
4. Check the outdoor coil temperature sensor — measure its resistance
   and compare to the manufacturer's chart.
5. Measure voltage at the reversing valve solenoid during a defrost
   call. If voltage is present but the valve doesn't shift, the valve
   or solenoid is faulty.
6. Verify the outdoor fan motor stops during defrost. If it continues
   running, the defrost relay or control board is not switching the
   fan off.

# Common fix
Replace the defrost control board or timer. If the outdoor coil
temperature sensor is faulty, replace it. If the reversing valve solenoid
is open-circuit, replace the coil. After repair, manually initiate a
defrost cycle to confirm ice clears completely and the system returns
to heating mode automatically.

# Estimated repair time
1–3 hours for defrost board, sensor, or solenoid replacement. Allow
additional time for ice to melt before testing (or manually thaw with
warm water, never scrape ice from coil fins).

# What to check first
Observe the outdoor unit for ice coverage and time the defrost interval.
If defrost never initiates, check the outdoor coil temperature sensor
first — it's the most common single point of failure.

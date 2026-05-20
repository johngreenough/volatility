---
fault: "Compressor mechanical wear (valve / scroll / bearing)"
severity: high
typical_lead_time_days: 3-21
symptoms_features:
  - actualCompressorRPM_max_low
  - electricCurrent_max_high
  - powerFactor_min_low
  - vaporLinePressure_max_high
  - liquidLinePressure_max_low
  - outdoorUnitPower_max_high
tools_required:
  - Refrigerant gauge manifold
  - Clamp meter (true-RMS)
  - Megger / insulation tester
  - Recovery machine + cylinder
  - Brazing torch + filler rod
  - Vacuum pump
  - Lifting strap or compressor cart (heavy units)
  - Replacement compressor (matched model + oil charge)
related_faults:
  - "Capacitor degradation"
  - "Liquid floodback"
  - "Loss of lubrication"
---

# Description
A compressor with worn discharge valves, damaged scroll tips, or worn
bearings loses pumping efficiency. The defining signature is the
high-side pressure failing to build while the low-side fails to pull down
— the compressor is spinning but not moving as much refrigerant per
revolution. Current draw rises (the motor works harder against internal
leakage) and power factor degrades. Unlike capacitor degradation, the
mechanical symptoms persist after a capacitor swap.

# Sensor signature
- **vaporLinePressure elevated AND liquidLinePressure depressed** — the
  compressor cannot maintain the normal pressure differential. This
  combination is the strongest mechanical-failure indicator.
- **electricCurrent high, powerFactor low, outdoorUnitPower high**.
- **actualCompressorRPM** may read at or below command. Inverter-driven
  units may ramp to maximum and still fail to satisfy demand.
- Audibly: knocking, rattling, or a "gurgling" sound from the compressor
  shell on shutdown.

# Common causes
- End-of-life wear (10–15+ years of cycling).
- Repeated liquid floodback eroding valve plates.
- Loss of lubrication from refrigerant migration or oil dilution.
- Acid in the system from a previous burnout that was not properly cleaned.

# Diagnostic steps
1. Rule out cheaper causes first: verify charge is correct, condenser is
   clean, and capacitor is healthy. Mechanical wear is the diagnosis of
   exclusion when symptoms persist after those are addressed.
2. Pressure test: with the system running, note the compression ratio
   (high-side / low-side absolute pressure). A healthy system at design
   conditions is typically 2.5:1 to 4:1. A wearing compressor will fail
   to reach that.
3. Megger the windings line-to-line and line-to-ground. Acceptable
   readings rule out an electrical fault.
4. Pump-down test (where the service valves allow): the suction side
   should pull into a vacuum within minutes if the compressor is sound.

# Common fix
Compressor replacement. Repair in the field is not economic on hermetic
units. Replace the liquid line drier at the same time, pull a deep
vacuum, and recharge by weight. If acid is detected (from a burnout),
include a suction-line drier and plan a recheck at 48 hours.

# Estimated repair time
4–8 hours including recovery, replacement, evacuation, recharge, and
verification.

# What to check first
Compression ratio under steady-state load. If it is well below normal
after charge, capacitor, and airflow are verified, the compressor is the
remaining explanation.

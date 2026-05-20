---
fault: "Dirty / restricted condenser coil"
severity: low
typical_lead_time_days: 7-45
symptoms_features:
  - liquidLinePressure_max_high
  - liquidLineTemp_max_high
  - electricCurrent_max_high
  - outdoorUnitPower_max_high
  - vaporLinePressure_max_high
  - ambientTemp_max_high
tools_required:
  - Garden hose with low-pressure nozzle
  - No-rinse coil cleaner (alkaline for outdoor coils)
  - Fin comb (matched FPI)
  - Soft brush
  - Refrigerant gauge manifold (for verification)
related_faults:
  - "Condenser fan motor failure"
  - "Overcharge"
---

# Description
Restricted airflow across the condenser coil raises the condensing
temperature, which raises high-side pressure, which forces the compressor
to work harder against a larger pressure differential. Power draw rises,
efficiency falls, and on hot days the unit may trip the high-pressure
switch. Cottonwood, dryer-vent lint, mowed grass, and accumulated dust
are the usual culprits.

# Sensor signature
- **liquidLinePressure elevated** above baseline at the same ambient.
- **liquidLineTemp elevated** in proportion.
- **electricCurrent and outdoorUnitPower both elevated.** This combination
  — pressure up, power up — is the defining signature; contrast with a
  refrigerant undercharge where both are *down*.
- The effect scales with ambient temperature: the dirtier the coil, the
  steeper the slope of high-side pressure vs ambient.

# Common causes
- Cottonwood seed accumulation (early summer, especially in the upper
  Midwest and Northeast).
- Proximity to dryer vents, parking lots, gravel roads.
- Mowing debris blown into the coil.
- Bent fins from physical impact reducing effective face area.

# Diagnostic steps
1. Visual inspection of the outdoor coil from all four sides. Strong
   light from inside the unit helps reveal a packed coil.
2. Check the fan blade pitch and motor — a slowing or wobbling fan
   produces similar symptoms.
3. If pressures are high but the coil looks clean, suspect overcharge or
   non-condensables (air) in the system.

# Common fix
1. De-energize and lock out.
2. Remove the top grille and fan assembly to access the coil interior.
3. Vacuum loose debris from inside out.
4. Apply no-rinse coil cleaner per label, dwell 5–10 minutes.
5. Rinse gently from inside out with low-pressure water; never use a
   pressure washer (it folds fins).
6. Comb any bent fin areas.
7. Reassemble, restore power, verify pressures return to baseline at
   matched ambient.

# Estimated repair time
1–2 hours.

# What to check first
Visual inspection. This fault is almost never misdiagnosed once eyes are
on the coil — but it is frequently missed because nobody looks.

---
fault: "Non-condensables (air) in refrigerant system"
severity: medium
typical_lead_time_days: 1-14
symptoms_features:
  - liquidLinePressure_max_high
  - compressorDischargeTemp_max_high
  - electricCurrent_max_high
  - outdoorUnitPower_max_high
  - subcooling_max_low
tools_required:
  - Refrigerant gauge manifold
  - Digital thermometer with pipe clamp probes
  - Recovery machine + cylinder
  - Vacuum pump (two-stage, 25+ micron capability)
  - Micron gauge
  - Nitrogen regulator and tank (for triple evacuation)
related_faults:
  - "Dirty / restricted condenser coil"
  - "Refrigerant overcharge"
  - "High compressor discharge temperature"
---

# Description
Non-condensable gases — primarily air and nitrogen — trapped in the
refrigerant circuit occupy condenser volume that should be used for
refrigerant condensation. Unlike refrigerant, these gases do not condense
at operating pressures, so they accumulate in the top of the condenser
and raise head pressure without contributing to heat transfer. The HVAC
Handbook maintenance section specifies regular purging of systems and
emphasizes that the system should be purged through provided means, with
the purge valve opened until refrigerant shows, then closed.

# Sensor signature
- **liquidLinePressure elevated** above expected value for the current
  ambient temperature — this mimics a dirty condenser or overcharge.
- **compressorDischargeTemp elevated** — higher compression ratio from
  artificially elevated head pressure.
- **subcooling normal or slightly low** — this is the differentiator.
  A dirty condenser shows high pressure with normal subcooling. An
  overcharge shows high pressure with high subcooling. Non-condensables
  show high pressure with normal or low subcooling because the
  effective condensing surface is reduced.
- **electricCurrent and outdoorUnitPower elevated** from higher
  compression work.

# Common causes
- Inadequate evacuation before charging (most common). A vacuum
  of ≤500 microns held for 10+ minutes is required.
- System opened for service without proper evacuation afterward.
- Refrigerant contamination from a failed recovery machine or
  contaminated supply cylinder.
- Decomposition gases from a compressor burnout remaining in the
  system after repair.
- Leak on the low side of a system operating in vacuum (suction
  side below atmospheric on low-charge R-410A systems or ammonia
  chillers).

# Diagnostic steps
1. Measure high-side pressure and compare to the expected condensing
   pressure for the current ambient. Pressure consistently above
   expected with a clean condenser suggests non-condensables.
2. Measure subcooling. If subcooling is normal or low despite elevated
   head pressure, non-condensables are the likely cause (overcharge
   would show high subcooling; dirty condenser would show reduced
   airflow).
3. Allow the system to sit idle until pressures equalize and
   temperatures stabilize to ambient. At ambient temperature, compare
   the equalized system pressure to the saturation pressure for the
   refrigerant at that temperature (from a PT chart). If the system
   pressure is significantly higher than saturation, air is present.
4. If the system has a purge provision, open the purge valve at the
   high point of the condenser. Purge slowly until liquid refrigerant
   appears, then close.

# Common fix
Recover the entire charge, perform a proper triple evacuation (evacuate,
break vacuum with dry nitrogen, evacuate, break with nitrogen, final
evacuation to ≤500 microns), hold the vacuum for decay testing, then
recharge by weight. A triple evacuation is more effective at removing
moisture and non-condensables than a single deep pull. Replace the
liquid line drier after evacuation.

# Estimated repair time
2–4 hours for full recovery, triple evacuation, and recharge.

# What to check first
The equalized system pressure vs. ambient saturation pressure test. If
the system has been off for 4+ hours and the pressures exceed the PT
chart value by more than 5 psi, non-condensables are almost certainly
present.

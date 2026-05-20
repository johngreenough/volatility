---
fault: "Dirty / restricted evaporator coil"
severity: low
typical_lead_time_days: 14-90
symptoms_features:
  - airflowRate_max_low
  - supplyAirTemp_max_low
  - vaporLinePressure_max_low
  - indoorCoilTemp_min_low
  - staticPressureDrop_max_high
tools_required:
  - Soft brush or vacuum with brush attachment
  - No-rinse evaporator coil cleaner (self-rinsing foam)
  - Fin comb (matched FPI)
  - Static pressure manometer
  - Condensate pan cleaner / biocide tablets
related_faults:
  - "Evaporator coil freeze-up"
  - "Indoor blower motor failure or degradation"
  - "Dirty / restricted condenser coil"
---

# Description
Accumulated dirt, dust, pet hair, and biological growth on the evaporator
coil restricts airflow and insulates the heat transfer surface. The coil
temperature drops as less air passes over it, potentially triggering
freeze-up. Capacity degrades gradually — occupants may notice the system
running longer before the space reaches setpoint. The HVAC Handbook
maintenance schedule specifies monthly coil inspection and washing with
a hose to remove lint and foreign matter, plus routine filter replacement
as the first line of defense.

# Sensor signature
- **staticPressureDrop across the coil elevated** above baseline —
  direct measure of restriction.
- **airflowRate reduced** — less air passes through the fouled coil.
- **vaporLinePressure drops** — reduced heat absorption lowers suction
  pressure.
- **indoorCoilTemp may drop toward freezing** in severe cases.
- **supplyAirTemp lower than expected** — cold coil with reduced
  airflow produces very cold but very low volume air.

The onset is gradual over weeks to months, unlike a blower failure which
is sudden.

# Common causes
- Neglected air filter changes allowing particulate to reach the coil.
- Biological growth (mold, algae) in humid climates.
- Construction dust from renovations with the system running.
- Pet hair bypassing the filter frame.
- Deteriorated filter media allowing pass-through.

# Diagnostic steps
1. Inspect the evaporator coil face visually (may require removing
   the access panel). A flashlight from the downstream side reveals
   blockage.
2. Measure static pressure drop across the coil and compare to
   manufacturer baseline. A drop significantly above specification
   confirms restriction.
3. Check the air filter — if it is clean but the coil is dirty, the
   filter may be incorrectly sized or have gaps around the frame.
4. Inspect the condensate drain pan for standing water or biological
   growth (a secondary indicator of moisture and biological issues on
   the coil).

# Common fix
1. De-energize the unit.
2. Remove the access panel to expose the evaporator coil.
3. Apply no-rinse self-rinsing foam coil cleaner. Allow the foam to
   penetrate for 10–15 minutes.
4. The condensate from the foam drains into the pan — verify the
   condensate drain is clear.
5. For severe buildup, use a soft brush gently in the direction of
   the fins. Never use high-pressure water on an evaporator (risk of
   fin damage and water damage to surrounding components).
6. Comb any bent fins with a fin comb.
7. Treat the condensate pan with biocide tablets to prevent biological
   growth recurrence.
8. Replace the air filter and verify proper seating.
9. Restore power and verify airflow and coil temperatures return to
   baseline.

# Estimated repair time
1–2 hours including access, cleaning, drain verification, and reassembly.

# What to check first
Air filter condition. If the filter is heavily soiled or missing, the
coil is almost certainly dirty too.

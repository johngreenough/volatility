---
fault: "Condensate drain blockage"
severity: low
typical_lead_time_days: 7-30
symptoms_features:
  - condensatePanLevel_max_high
  - indoorHumidity_max_high
  - waterLeakDetected_true
tools_required:
  - Wet/dry vacuum
  - Compressed nitrogen or CO2 cartridge
  - Condensate drain pan cleaner / biocide tablets
  - Flexible drain brush or snake
  - PVC glue and fittings (if drain trap needs repair)
  - Float switch (for installation if missing)
related_faults:
  - "Dirty / restricted evaporator coil"
  - "Evaporator coil freeze-up"
---

# Description
The condensate drain removes water that condenses on the evaporator coil
during cooling operation. When the drain line, trap, or pan outlet becomes
blocked — by algae, slime, insects, or debris — water backs up into the
drain pan and eventually overflows. This causes ceiling water damage,
mold growth, and potential electrical hazards if water reaches the blower
motor or control board. The HVAC Handbook maintenance schedule recommends
monthly inspection of condensate drain systems and cleaning of spray
piping and nozzles to prevent blockage. Many building codes now require
a secondary drain pan or a float switch that shuts down the unit before
overflow.

# Sensor signature
- **condensatePanLevel rising** — if a float switch or water sensor
  is installed, this is the primary trigger.
- **waterLeakDetected** — visible water around the air handler,
  dripping from the ceiling, or water stains.
- **indoorHumidity elevated** — reduced dehumidification if the
  system shuts down on float switch.
- Sensor data may otherwise look normal — pressures, temperatures,
  and current are unaffected by a drain blockage.

# Common causes
- Algae and slime growth in the drain line (most common, especially
  in humid climates).
- Insect nesting (wasps, mud daubers) in the drain line outlet.
- Improperly sloped drain line creating a low point that traps water
  and sediment.
- Missing or dry P-trap allowing conditioned air to blow through the
  drain line instead of water flowing out.
- Debris from construction or filter disintegration blocking the pan
  outlet.

# Diagnostic steps
1. Locate the drain pan and inspect for standing water. Water in the
   pan above the outlet level confirms a blockage downstream.
2. Check the drain line outlet (outside the building or at a floor
   drain). If no water is dripping during cooling operation, the line
   is blocked.
3. Check the P-trap — it should be filled with water. A dry trap
   allows air to blow through, preventing drainage.
4. Inspect the drain pan itself for cracks, corrosion, or debris at
   the outlet.

# Common fix
1. De-energize the unit.
2. Wet-vac the standing water from the drain pan.
3. Clear the drain line by blowing compressed nitrogen from the pan
   outlet toward the termination point, or use a flexible brush/snake.
4. Flush the line with a mixture of warm water and white vinegar or
   commercial biocide.
5. Install biocide tablets in the drain pan to prevent algae regrowth.
6. Verify the drain line has proper slope (minimum 1/8" per foot fall).
7. If no float switch is present, install one as a safety measure.
8. Restore power and verify water flows freely at the drain termination
   during cooling operation.

# Estimated repair time
0.5–1 hour for routine drain clearing. 2–3 hours if the drain line
needs rerouting or a float switch installation.

# What to check first
Water at the drain termination point during cooling operation. If the
unit is running and no water is coming out, the drain is blocked.

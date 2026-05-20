---
fault: "Ductwork air leakage or insulation failure"
severity: low
typical_lead_time_days: 30-365
symptoms_features:
  - supplyAirTemp_max_high
  - airflowRate_max_low
  - indoorTemp_deviation_high
  - compressorRunTime_max_high
  - energyConsumption_max_high
tools_required:
  - Duct leakage tester (blower door or duct blaster)
  - Smoke pencil or theatrical fog machine
  - Anemometer or balancing hood
  - Static pressure manometer
  - UL 181 approved duct tape or mastic sealant
  - Duct insulation wrap (R-6 or R-8 as required)
  - Sheet metal screws and draw bands
related_faults:
  - "Dirty / restricted evaporator coil"
  - "Indoor blower motor failure or degradation"
---

# Description
Leaky or uninsulated ductwork can waste 20–30% of conditioned air before
it reaches the occupied space. The HVAC Handbook notes that duct systems
are the only part of the system not factory-assembled — each installation
is custom — and duct heat loss is a significant factor in system
performance. Leaks at joints, takeoffs, and boot connections dump
conditioned air into unconditioned spaces (attics, crawlspaces, wall
cavities). Failed insulation causes condensation on cold ducts in
humid climates and heat gain/loss through duct walls.

# Sensor signature
- **supplyAirTemp at registers higher than expected** — conditioned
  air warms (cooling mode) or cools (heating mode) in transit through
  uninsulated or leaky ducts.
- **airflowRate at registers lower than expected** — air is escaping
  before reaching the room.
- **indoorTemp deviation between zones** — rooms far from the air
  handler are underserved.
- **compressorRunTime extended** — system runs longer to satisfy
  demand because delivered capacity is reduced.
- **energyConsumption elevated** — higher utility bills without
  obvious equipment fault.
- Refrigerant pressures and equipment electrical readings are typically
  normal — the fault is in the distribution, not the equipment.

# Common causes
- Disconnected or separated duct joints (especially flex duct at boot
  connections).
- Deteriorated duct tape at seams (standard cloth duct tape fails in
  3–5 years; only UL 181 tape or mastic is rated for permanent
  sealing).
- Crushed or kinked flex duct in attics or crawlspaces.
- Missing or displaced insulation on attic or exterior-exposed ductwork.
- Condensation damage to ductboard (fiberglass duct) causing
  delamination.
- Construction damage — trades cutting, stepping on, or displacing
  ductwork.

# Diagnostic steps
1. Measure supply air temperature at the air handler and at the
   farthest register. Temperature difference >3°F in cooling indicates
   duct heat gain.
2. Measure airflow at each register with a balancing hood and compare
   to design values. Significant deficiency in specific branches points
   to a leak or restriction in that run.
3. Measure total system static pressure at the supply and return
   plenums. Excessively low static pressure with reduced airflow
   suggests leakage rather than restriction.
4. Visually inspect accessible ductwork for disconnected joints,
   crushed sections, and missing insulation.
5. Use a smoke pencil at joints and seams while the system is running
   to identify leak locations.
6. For comprehensive assessment, perform a duct leakage test with a
   duct blaster to quantify total leakage in CFM25.

# Common fix
Seal all accessible duct joints with UL 181 approved mastic or tape.
Reconnect any separated joints and secure with sheet metal screws and
draw bands. Replace damaged insulation with appropriately rated wrap.
Straighten any kinked or crushed flex duct sections. For inaccessible
ductwork, aerosol duct sealing (Aeroseal) can seal leaks from the
inside.

# Estimated repair time
2–6 hours for typical residential duct sealing and insulation repair.
Longer for extensive commercial ductwork or inaccessible runs.

# What to check first
Supply air temperature at the register versus at the air handler. A
large delta-T across the duct run is the quickest indicator of duct
losses without any specialized equipment.

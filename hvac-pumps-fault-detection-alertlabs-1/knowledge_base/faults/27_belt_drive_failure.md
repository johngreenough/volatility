---
fault: "Belt drive failure or degradation (fan/blower)"
severity: medium
typical_lead_time_days: 7-60
symptoms_features:
  - airflowRate_max_low
  - indoorFanRPM_max_low
  - supplyAirTemp_max_high
  - staticPressure_max_low
tools_required:
  - Replacement V-belts (matched to pulley size and number)
  - Belt tension gauge
  - Straightedge or laser alignment tool
  - Adjustable wrench set
  - Spare motor sheave (if grooves are worn)
related_faults:
  - "Indoor blower motor failure or degradation"
  - "Ductwork air leakage or insulation failure"
---

# Description
Many commercial air handlers and some residential systems use V-belt
drives to connect the motor to the blower or fan. Belt drives offer
speed adjustability through sheave changes but introduce a maintenance-
dependent failure point. The HVAC Handbook maintenance schedule specifies
monthly belt inspection and notes that belts should feel "live" when
struck by hand — not stiff, cracked, or glazed. The motor maintenance
chapter notes that unusual belt wear indicates pulley misalignment, and
that belt-tightening adjustment should be monitored to avoid running
out of travel. Belts that are too tight cause rapid bearing wear; too
loose causes slipping, squealing, and reduced airflow.

# Sensor signature
- **airflowRate gradually declining** as belts stretch and slip.
- **indoorFanRPM below design** — the fan is not reaching full speed.
- **supplyAirTemp higher than expected** in cooling (or lower in
  heating) — reduced airflow means less heat transfer.
- **staticPressure drop lower than expected** on the supply side —
  less air being moved.
- **Audible symptoms**: squealing on startup (belt slip), chirping
  during operation (misalignment), or sudden silence (belt breakage).

# Common causes
- Normal wear and stretching over time (V-belts typically last 1–3
  years depending on load and environment).
- Pulley misalignment causing uneven belt wear and premature failure.
- Excessive or insufficient belt tension.
- Oil or grease contamination on the belt (destroys rubber compound).
- Incorrect belt size or type installed during replacement.
- Worn pulley grooves that no longer grip the belt properly.
- Environmental exposure — heat, ozone, and chemical fumes degrade
  belt rubber.

# Diagnostic steps
1. Listen for squealing on startup — this is the classic belt-slip
   symptom.
2. De-energize and open the blower compartment. Inspect the belt
   visually: cracking, glazing (shiny contact surface), fraying,
   or chunks missing indicate replacement is needed.
3. Check belt tension — press the belt at the midpoint between
   pulleys. It should deflect approximately 1/64" per inch of span
   length. Use a belt tension gauge for precision.
4. Check pulley alignment with a straightedge across both sheave
   faces. Misalignment causes the belt to ride on one side and wear
   unevenly.
5. Inspect pulley groove condition — worn grooves (dished, polished,
   or widened) will not grip a new belt properly.
6. Verify the motor mounting adjustment has not bottomed out — if
   the motor slide base is at maximum travel, the belt cannot be
   properly tensioned.

# Common fix
Replace worn belts with matched replacements (same width, length, and
profile). Always replace belts in matched sets on multi-belt drives.
Align pulleys with a straightedge or laser alignment tool. Set belt
tension per manufacturer specification. Replace worn sheaves — a new
belt on a worn pulley will fail prematurely. During long shutdown
periods, relieve belt tension and store removed belts in a cool, dry
place away from ozone sources (electric motors, transformers).

# Estimated repair time
0.5–1 hour for belt replacement and tension adjustment. 1–2 hours if
sheave replacement or realignment is required.

# What to check first
Visual belt condition and tension. A glazed, cracked, or loose belt
is immediately apparent and takes seconds to diagnose.

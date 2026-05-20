---
fault: "Refrigerant overcharge"
severity: medium
typical_lead_time_days: 1-7
symptoms_features:
  - liquidLinePressure_max_high
  - liquidLineTemp_max_low
  - vaporLinePressure_max_high
  - electricCurrent_max_high
  - outdoorUnitPower_max_high
  - subcooling_max_high
tools_required:
  - Refrigerant gauge manifold
  - Digital thermometer with pipe clamp probes
  - Refrigerant scale
  - Recovery machine + cylinder
  - Superheat/subcooling calculator
related_faults:
  - "Dirty / restricted condenser coil"
  - "Non-condensables in system"
---

# Description
An overcharged system contains more refrigerant mass than the condenser
can condense at design conditions. Excess liquid backs up in the condenser,
reducing effective condensing surface area and raising both high-side
pressure and subcooling. The compressor works against elevated head
pressure, consuming more power and running hotter. In extreme cases,
liquid refrigerant can migrate to the compressor crankcase during off
cycles, causing slugging on startup. The most common cause is improper
charging after a service call.

# Sensor signature
- **liquidLinePressure elevated** — excess refrigerant raises
  condensing pressure.
- **subcooling elevated** (often >15°F) — the hallmark of overcharge.
  Normal subcooling is typically 8–12°F for TXV systems.
- **liquidLineTemp depressed** relative to condensing pressure — liquid
  is being subcooled more than normal.
- **vaporLinePressure may be slightly elevated**.
- **electricCurrent and outdoorUnitPower elevated** — compressor works
  against higher head pressure.

Note: elevated high-side pressure with high subcooling differentiates
overcharge from dirty condenser (which shows high pressure with normal
or low subcooling) and from non-condensables (which show high pressure
with normal subcooling but elevated discharge temperature).

# Common causes
- Technician added refrigerant by pressure without weighing the charge.
- Refrigerant added to compensate for a symptom (low superheat) without
  diagnosing the root cause (e.g., restricted metering device).
- System modification (shorter line set) without adjusting charge.
- Recovered refrigerant re-added without verifying the nameplate charge.

# Diagnostic steps
1. Measure subcooling at the liquid line. Subcooling consistently above
   the manufacturer's target (typically >15°F for TXV systems, or above
   nameplate spec) is the primary indicator of overcharge.
2. Compare high-side pressure to expected condensing pressure for the
   current ambient. Overcharge raises it above the dirty-condenser
   threshold even with a clean coil.
3. Verify the condenser coil is clean and the condenser fan is running
   at full speed to rule out airflow restriction.
4. Calculate the total charge in the system if possible — weigh out and
   compare to nameplate.

# Common fix
Recover excess refrigerant until subcooling returns to the manufacturer's
specified range. Ideally, recover the entire charge, pull a vacuum, and
recharge by weight per the nameplate. This ensures accuracy and avoids
guesswork.

# Estimated repair time
0.5–1.5 hours to recover excess charge and verify subcooling.

# What to check first
Subcooling measurement. If it is significantly above the manufacturer's
target and the condenser coil is clean, overcharge is the most likely
explanation.

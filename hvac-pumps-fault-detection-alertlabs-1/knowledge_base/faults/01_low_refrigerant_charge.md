---
fault: "Low refrigerant charge / slow leak"
severity: medium
typical_lead_time_days: 7-30
symptoms_features:
  - vaporLinePressure_max_low
  - liquidLinePressure_max_low
  - indoorSuctionPressure_max_low
  - vaporLineTemp_max_high
  - liquidLineTemp_max_low
  - electricCurrent_max_low
tools_required:
  - Refrigerant gauge manifold (matched to refrigerant type)
  - Electronic refrigerant leak detector (or UV dye kit)
  - Vacuum pump
  - Refrigerant scale
  - Recovery machine and recovery cylinder
  - Brazing torch + filler rod (for hard-piped leaks)
related_faults:
  - "TXV or metering device malfunction"
  - "Reversing valve internal bypass"
---

# Description
A refrigerant undercharge — usually from a slow leak — reduces both
low-side and high-side pressures. With less refrigerant mass moving through
the evaporator, less heat is absorbed, suction superheat climbs, and the
compressor sees lighter load (often slightly lower current draw). Left
unaddressed, an undercharge causes evaporator icing and eventually
compressor failure from inadequate suction cooling and oil return.

# Sensor signature
- **Both vapor and liquid pressures sit below the unit's baseline** at
  matched ambient and indoor demand conditions. This combination is the
  defining signature.
- **vaporLineTemp rising** while suction pressure falls indicates increased
  superheat — classic undercharge.
- **liquidLineTemp** often dips slightly (less subcooling).
- Power and current typically *drop* slightly rather than rise (contrast
  with dirty condenser, where they rise).

A monotonic week-over-week drift in low-side pressure with otherwise
unchanged operating conditions is the strongest evidence of a slow leak.

# Common causes
- Schrader valve core leakage at service ports.
- Brazed joint fatigue at vibration points (around the compressor, line set
  penetrations).
- Corrosion pinholes on outdoor coil U-bends.
- Improper recent service work (under-charged after a repair).

# Diagnostic steps
1. Verify symptoms are not explained by low indoor load or low ambient
   first (a heat pump in heating mode at low ambient can mimic this).
2. Connect gauges. Confirm low-side and high-side both below target for
   the current ambient.
3. Calculate superheat at the suction line near the compressor. Elevated
   superheat (>15°F for fixed orifice, or floating high for TXV systems)
   confirms undercharge.
4. Leak-test with electronic detector starting at Schrader cores, then
   brazed joints, then evaporator and condenser coils.

# Common fix
Locate and repair the leak first — adding charge to a leaking system is
unethical and short-lived. After repair, recover any remaining charge,
pull a deep vacuum (≤500 microns), and recharge by weight per the
nameplate. Verify pressures and superheat/subcooling at steady state.

# Estimated repair time
2–4 hours typical, longer if the leak is at an evaporator coil and the
indoor unit must be opened.

# What to check first
Schrader valve cores at both service ports — a 30-second swap fixes a
surprising share of slow-leak cases.

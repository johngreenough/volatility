---
fault: "High compressor discharge temperature"
severity: high
typical_lead_time_days: 1-14
symptoms_features:
  - compressorDischargeTemp_max_high
  - vaporLineTemp_max_high
  - electricCurrent_max_high
  - liquidLinePressure_max_high
  - vaporLinePressure_max_low
tools_required:
  - Digital thermometer with pipe clamp probe
  - Refrigerant gauge manifold
  - Clamp meter (true-RMS)
  - Superheat/subcooling calculator
related_faults:
  - "Low refrigerant charge / slow leak"
  - "Dirty / restricted condenser coil"
  - "Compressor mechanical wear"
  - "Reversing valve internal bypass"
---

# Description
Compressor discharge temperature rises when the compression ratio is
abnormally high, when suction gas is excessively superheated, or when
the compressor loses internal efficiency. Sustained discharge temperatures
above 225°F (107°C) accelerate oil breakdown, carbonize valve seats, and
degrade winding insulation. On Daikin units, error F3 triggers when the
discharge pipe thermistor detects temperature above the protection
threshold, and the system reduces compressor frequency or shuts down to
protect the compressor.

# Sensor signature
- **compressorDischargeTemp above 225°F (107°C)** — the primary alarm
  threshold.
- **vaporLineTemp elevated** — high suction superheat from undercharge,
  restricted metering device, or low airflow.
- **vaporLinePressure low** — less refrigerant mass cooling the motor.
- **liquidLinePressure may be elevated** (dirty condenser) or low
  (undercharge), depending on root cause.
- **electricCurrent elevated** — high compression ratio demands more
  work.

# Common causes
- Low refrigerant charge (high superheat = hot suction gas = hot
  discharge).
- Restricted airflow over the evaporator (dirty filters, blocked
  return).
- Dirty condenser coil driving up condensing pressure and compression
  ratio.
- Compressor mechanical wear (internal leakage recirculates hot gas).
- Reversing valve bypass (hot discharge gas leaks into suction).
- Non-condensables (air) in the system raising head pressure.
- Operating outside design conditions (extreme ambient temperature).

# Diagnostic steps
1. Measure discharge temperature with a pipe clamp probe at the
   discharge line within 6 inches of the compressor.
2. Measure superheat at the suction line. High superheat (>20°F)
   points to undercharge or evaporator airflow restriction.
3. Measure subcooling at the liquid line. Low subcooling with high
   discharge temp = undercharge. High subcooling = overcharge or
   dirty condenser.
4. Calculate compression ratio (high-side absolute / low-side absolute
   pressure). A ratio above 4:1 at normal operating conditions suggests
   a condenser or charge issue.
5. Verify condenser coil cleanliness and fan operation.
6. If superheat, charge, and airflow are all normal, suspect compressor
   mechanical wear or reversing valve bypass.

# Common fix
Address the root cause: recharge the system (after leak repair), clean
the condenser coil, replace air filters, or repair the metering device.
If the compressor itself is the cause (worn valves or scrolls), plan for
compressor replacement. On Daikin units with F3, verify the discharge
pipe thermistor is reading accurately before condemning the system —
a faulty thermistor can trigger a false F3.

# Estimated repair time
1–3 hours for charge correction or condenser cleaning. 4–8 hours if
compressor replacement is required.

# What to check first
Superheat and condenser cleanliness — these two measurements narrow
the root cause in under 10 minutes.

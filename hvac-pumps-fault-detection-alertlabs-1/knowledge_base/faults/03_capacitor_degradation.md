---
fault: "Run capacitor degradation (compressor / condenser fan)"
severity: medium
typical_lead_time_days: 14-60
symptoms_features:
  - powerFactor_min_low
  - electricCurrent_max_high
  - actualCompressorRPM_max_low
  - outdoorUnitIncomingVoltage_max_high
tools_required:
  - Multimeter with capacitance (μF) mode
  - Insulated screwdriver
  - Replacement dual-run capacitor (matched MFD + voltage rating)
  - Capacitor discharge resistor (or insulated bleeder)
related_faults:
  - "Compressor mechanical wear"
  - "Hard-start condition"
---

# Description
Run capacitors lose capacitance gradually due to dielectric breakdown from
heat cycling, age, and voltage transients. A weakened capacitor reduces the
phase shift on the motor's start winding, which lowers the motor's effective
torque and power factor. The compressor draws more current to do the same
work and may struggle to reach rated RPM, especially under high ambient load.

# Sensor signature
A degrading run capacitor most often presents as:
- **powerFactor dropping** below the unit's baseline (often the earliest signal).
- **electricCurrent rising** at similar load/ambient conditions.
- **actualCompressorRPM** lagging command, or short-cycling on overload.
- Line voltage may look normal or slightly elevated (lighter load on the grid).

Because power factor degrades before mechanical symptoms appear, this fault is
a strong early-warning candidate — frequently 2–8 weeks of lead time.

# Common causes
- Age (electrolytic dielectric dries out; 5–10 years is typical service life).
- Sustained operation at high ambient temperatures.
- Voltage surges or repeated brown-outs.
- Manufacturing variance (oil-filled units occasionally fail early).

# Diagnostic steps
1. **De-energize and lock out** the unit at the disconnect.
2. Discharge the capacitor across its terminals with an insulated bleeder
   resistor before touching the leads.
3. Measure capacitance on each section (HERM and FAN) with a multimeter in
   μF mode. Compare to the rating printed on the can.
4. A reading more than ±6% off rated MFD is out of spec; >10% is failed.
5. Inspect the case for bulging, oil leakage, or burn marks.

# Common fix
Replace with a matched dual-run capacitor of identical MFD (both sections)
and voltage rating ≥ original. Verify polarity of HERM / FAN / C terminals
before reconnecting. Restore power and confirm steady-state current and
power factor return to baseline.

# Estimated repair time
0.5–1.5 hours including diagnosis and verification.

# What to check first
Power factor trend over the last 30 days. If it has drifted downward
monotonically without a load-pattern explanation, the capacitor is the most
likely culprit before disassembling anything else.

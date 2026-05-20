---
fault: "TXV or metering device malfunction"
severity: medium
typical_lead_time_days: 3-21
symptoms_features:
  - vaporLineTemp_max_high
  - vaporLinePressure_max_low
  - liquidLineTemp_max_low
  - indoorCoilTemp_min_low
  - electricCurrent_max_low
  - supplyAirTemp_max_high
tools_required:
  - Refrigerant gauge manifold
  - Digital thermometer with pipe clamp probes (suction and liquid)
  - Superheat/subcooling calculator or chart
  - Daikin service checker (for EEV step verification on inverter units)
  - TXV replacement kit (matched tonnage and refrigerant)
  - Brazing torch + filler rod
  - Recovery machine + cylinder
  - Vacuum pump
related_faults:
  - "Low refrigerant charge / slow leak"
  - "Evaporator coil freeze-up"
  - "Liquid floodback"
---

# Description
The thermostatic expansion valve (TXV) or electronic expansion valve (EEV)
meters liquid refrigerant into the evaporator. When the valve malfunctions
— stuck partially closed, stuck open, sensing bulb detached, or EEV
stepper motor failed — the evaporator receives the wrong amount of
refrigerant. A restricted valve starves the evaporator (high superheat,
low capacity). A stuck-open valve floods it (low superheat, risk of liquid
slugging). On Daikin inverter units, the EEV is controlled by the outdoor
unit PCB with a target superheat; stepper motor failure causes erratic
superheat readings.

# Sensor signature
**Stuck closed / restricted:**
- **vaporLineTemp elevated** — high superheat, refrigerant fully
  evaporates too early in the coil.
- **vaporLinePressure low** — evaporator is starved.
- **supplyAirTemp elevated** — reduced cooling capacity.
- **electricCurrent slightly low** — compressor sees reduced load.

**Stuck open / overfeeding:**
- **vaporLineTemp low** — liquid refrigerant reaches the suction line.
- **vaporLinePressure normal or slightly elevated**.
- **electricCurrent may spike** — compressor slugging liquid.
- Risk of compressor damage from liquid floodback.

# Common causes
- Sensing bulb lost contact with the suction line (TXV).
- Moisture or debris in the system blocking the valve orifice.
- Wax buildup from oil breakdown on the valve seat.
- Power element failure (diaphragm rupture) on TXV.
- Stepper motor failure or wiring fault on EEV (Daikin inverter units).
- Incorrect valve sizing after system modification.

# Diagnostic steps
1. Verify refrigerant charge is correct first — an undercharge mimics a
   restricted TXV.
2. Measure superheat at the evaporator outlet. Compare to manufacturer's
   target (typically 8–12°F for TXV systems). Superheat consistently
   above 20°F suggests restriction; below 5°F suggests overfeeding.
3. Measure subcooling at the condenser outlet. Normal subcooling with
   high superheat points to TXV restriction rather than undercharge.
4. Check the sensing bulb attachment — it must be firmly clamped to a
   clean section of suction line, insulated from ambient air.
5. On Daikin EEV systems: use the service checker to verify EEV step
   position. Compare actual steps to the target. If the valve is at
   maximum steps with high superheat, suspect a stuck valve body.
6. Tap the TXV body lightly with a wrench handle — a stuck valve will
   sometimes free momentarily, confirming the diagnosis.

# Common fix
For a detached sensing bulb, reattach securely with a proper clamp and
insulate. For a failed TXV, replace the valve (requires recovery, brazing,
evacuation, and recharge). Replace the liquid line drier at the same time.
On Daikin EEV systems, if the stepper motor is confirmed faulty, replace
the EEV assembly and verify step control from the outdoor PCB.

# Estimated repair time
1–2 hours for sensing bulb reattachment. 3–5 hours for TXV replacement
including recovery, brazing, evacuation, and recharge.

# What to check first
Sensing bulb position and superheat measurement. A loose bulb is the most
common and cheapest TXV "failure" — a 5-minute fix that avoids valve
replacement.

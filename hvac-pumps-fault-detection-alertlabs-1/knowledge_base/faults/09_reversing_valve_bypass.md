---
fault: "Reversing valve internal bypass (heat pump)"
severity: high
typical_lead_time_days: 3-14
symptoms_features:
  - vaporLinePressure_max_high
  - liquidLinePressure_max_low
  - supplyAirTemp_max_high
  - electricCurrent_max_high
  - outdoorUnitPower_max_high
  - compressorDischargeTemp_max_high
tools_required:
  - Refrigerant gauge manifold
  - Digital thermometer with pipe clamp probes
  - Clamp meter (true-RMS)
  - Multimeter (to check solenoid coil)
  - Replacement reversing valve (matched to system)
  - Brazing torch + filler rod
  - Recovery machine + cylinder
  - Vacuum pump
related_faults:
  - "Low refrigerant charge / slow leak"
  - "Compressor mechanical wear"
---

# Description
The reversing valve (four-way valve) switches refrigerant flow direction
between heating and cooling modes in a heat pump. When the valve develops
an internal leak — typically from erosion of the valve slide or seat — hot
discharge gas bypasses directly into the suction side. This reduces the
effective compression ratio and degrades capacity in both modes. On Daikin
units, error EA indicates a four-way valve abnormality detected by
comparing discharge pipe temperature and heat exchanger temperatures to
expected patterns after a mode change.

# Sensor signature
- **vaporLinePressure elevated** — discharge gas leaking into suction.
- **liquidLinePressure depressed** — reduced effective pumping.
- **compressorDischargeTemp elevated** — hot gas recirculation raises
  discharge temperature.
- **supplyAirTemp warmer than expected** in cooling mode, cooler than
  expected in heating mode — capacity loss in both directions.
- **electricCurrent elevated** — compressor works harder against
  internal bypass.
- The valve body may feel uniformly warm rather than having a distinct
  hot-to-cold temperature split across the ports.

# Common causes
- Erosion of the valve slide from debris or metal particles in the
  refrigerant stream.
- Contamination from a previous compressor burnout (acid and particulate
  damage).
- Solenoid coil failure leaving the valve in an intermediate position.
- Mechanical wear after extended service life (15+ years).

# Diagnostic steps
1. Measure temperature across all four valve ports with pipe clamp
   probes. A healthy valve shows a clear temperature split between
   the discharge port and suction port. If all four ports are within
   a few degrees, the valve is bypassing internally.
2. Check the solenoid coil — measure resistance (should read within
   manufacturer spec, typically 50–500 ohms). Apply/remove 24V to
   confirm the valve clicks and shifts.
3. Compare suction and discharge pressures to expected values. A
   bypassing valve shows an abnormally narrow pressure differential.
4. Rule out compressor mechanical wear first (which produces similar
   pressure symptoms) by verifying the valve temperature pattern.
5. On Daikin units with error EA: follow the service manual diagnostic
   tree — check the four-way valve coil, connector, and outdoor PCB
   output.

# Common fix
Replace the reversing valve. This is a major repair requiring full
refrigerant recovery, brazing the new valve in place (heat-sink the
valve body during brazing to avoid damaging internal seals), deep
evacuation, and recharge by weight. Replace the liquid line drier.
If the original failure was caused by contamination from a compressor
burnout, also install a suction-line drier.

# Estimated repair time
4–8 hours including recovery, valve replacement, evacuation, recharge,
and verification in both heating and cooling modes.

# What to check first
Temperature differential across the valve body. Uniform temperature
across all four ports is definitive for internal bypass — and it takes
30 seconds with a contact thermometer.

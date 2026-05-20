---
fault: "Supply voltage abnormality (low voltage / over-voltage)"
severity: medium
typical_lead_time_days: 0-14
symptoms_features:
  - electricCurrent_max_high
  - compressorRunTime_max_low
  - outdoorUnitPower_max_high
  - errorCode_present
tools_required:
  - Multimeter (AC voltage, true-RMS)
  - Clamp meter
  - Voltage data logger (for intermittent events)
  - Line voltage monitor/surge protector
related_faults:
  - "Compressor locked rotor / failure to start"
  - "Compressor electrical overload / overcurrent trip"
  - "Control board / PCB failure"
  - "Capacitor degradation"
---

# Description
HVAC equipment is rated for operation within ±10% of its nameplate
voltage. Sustained operation outside this range causes motor overheating,
reduced starting torque, capacitor stress, and PCB damage. Low voltage
forces motors to draw more current to produce rated power, leading to
overheating and premature failure. Over-voltage stresses insulation,
capacitors, and electronic components. On Daikin units, error U2 triggers
when the DC voltage detection circuit senses a drop below 150–200V
(model-dependent) or an over-voltage signal is received. The compressor
stops and attempts automatic restart after a 3-minute standby.

# Sensor signature
- **electricCurrent elevated** at low voltage — motors compensate by
  drawing more amperage.
- **compressorRunTime short** — trips on overload or the U2 protection
  activates.
- **outdoorUnitPower elevated** briefly before protection trip.
- **errorCode U2** on Daikin units, or repeated breaker trips on
  conventional units.
- Symptoms may be intermittent — coinciding with peak utility demand
  periods, brownouts, or other large-load equipment starting on the
  same circuit.

# Common causes
- Undersized electrical service or circuit wiring for the equipment
  load.
- Shared circuit with high-inrush equipment (elevator, well pump,
  electric dryer) causing voltage sag during startup.
- Utility brownout conditions during peak demand periods.
- Corroded or loose connections at the disconnect, breaker panel, or
  service entrance (high-resistance connection = voltage drop under
  load).
- Long wire runs between the breaker panel and equipment with
  insufficient wire gauge.
- Transformer tap set incorrectly (commercial buildings).
- On three-phase systems: phase imbalance (one leg significantly
  lower than the others).
- Power surge from lightning or utility switching events (over-voltage).

# Diagnostic steps
1. Measure voltage at the equipment disconnect with the system running
   under load. Compare to nameplate rating — voltage must be within
   ±10%.
2. If voltage is low under load but normal without load, there is a
   voltage drop problem in the wiring between the panel and equipment.
3. Measure voltage at the breaker panel with the system running. If
   it is also low, the problem is upstream (utility, service entrance,
   or panel connections).
4. Check for loose or corroded connections at every junction between
   the panel and the equipment — disconnect, whip connections, and
   terminal board.
5. On three-phase systems: measure all three phase voltages. Maximum
   allowable imbalance is 2% — calculate as:
   (max deviation from average / average) × 100.
6. For intermittent issues, install a voltage data logger at the
   disconnect for 24–72 hours to capture sag/surge events and
   correlate with symptoms.
7. On Daikin units with U2: also check the compressor harness
   connections — a loose harness can mimic a voltage fault.

# Common fix
Tighten all electrical connections from the panel to the equipment.
If wire gauge is inadequate for the circuit length, upgrade to a
larger gauge. If the utility supply is consistently low, contact the
utility company. Install a surge protector at the equipment disconnect
to protect against over-voltage events. For buildings with chronic
voltage issues, a buck-boost transformer can correct voltage to the
equipment's rated range.

# Estimated repair time
0.5–1 hour for connection tightening and voltage verification. 2–4
hours if wiring upgrade or buck-boost transformer installation is
required.

# What to check first
Voltage at the equipment disconnect under load. This single measurement
confirms or eliminates voltage as the root cause in under 60 seconds.

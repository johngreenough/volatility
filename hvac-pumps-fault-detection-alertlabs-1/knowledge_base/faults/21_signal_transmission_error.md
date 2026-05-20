---
fault: "Signal transmission error (indoor-outdoor communication)"
severity: medium
typical_lead_time_days: 0-7
symptoms_features:
  - systemStatus_offline
  - errorCode_present
  - compressorRunTime_max_low
tools_required:
  - Multimeter (AC/DC voltage, resistance)
  - Wire strippers and terminal connectors
  - Replacement communication cable (2-conductor shielded, 14-16 AWG)
  - Small screwdriver set
related_faults:
  - "Control board / PCB failure"
  - "Contactor or relay failure"
---

# Description
Split-system and mini-split HVAC units rely on a communication link
between the indoor and outdoor unit PCBs to coordinate compressor
speed, fan speed, mode selection, and error reporting. When this link
fails, the system cannot operate. On Daikin units, error U4 indicates
the indoor unit cannot receive valid data from the outdoor unit, and
error UA indicates a voltage mismatch between the two units. Error U7
(24/30/36 class only) indicates communication failure between PCBs
within the outdoor unit itself.

# Sensor signature
- **systemStatus offline** — the system shuts down or refuses to start.
- **errorCode U4, UA, or U7** displayed on the remote controller or
  LED panel.
- **No compressor or outdoor fan operation** despite an active call
  from the thermostat.
- Indoor blower may run briefly then stop, or not run at all.

# Common causes
- Loose or corroded terminal connections at the indoor or outdoor
  unit terminal board.
- Damaged communication wire — rodent damage, nail strike during
  construction, UV degradation on exposed runs.
- Incorrect wiring — reversed polarity, wrong wire gauge, or
  communication wire run in the same conduit as high-voltage power
  wiring (inducing noise).
- PCB failure on either the indoor or outdoor unit.
- Power surge or lightning damage to communication circuitry.
- Voltage mismatch — indoor and outdoor units powered from different
  phases or circuits with different voltages (error UA).
- On Daikin 24/30/36 class: inter-board connector fault within the
  outdoor unit (error U7).

# Diagnostic steps
1. Record the specific error code (U4, UA, or U7).
2. Power-cycle both the indoor and outdoor units (disconnect for 30
   seconds). If the error clears, it was likely caused by a transient
   power event or noise.
3. Inspect the communication wiring at both terminal boards — look
   for loose screws, corroded terminals, or incorrect wire landing.
4. Disconnect and reconnect each communication wire to ensure solid
   contact.
5. Measure resistance of the communication cable end-to-end to verify
   continuity (should read near zero) and check for short between
   conductors (should read open).
6. Verify both indoor and outdoor units are receiving the same rated
   voltage from the same circuit — mismatched power supplies cause
   UA errors.
7. If wiring checks pass and the error persists after power-cycle,
   the fault is in the PCB. Determine which unit by checking LED
   status on each board — the board without a blinking status LED
   after power-up is typically the failed unit.

# Common fix
Repair or replace damaged communication wiring. Tighten loose terminal
connections. If the wiring is intact and properly connected, replace the
faulty PCB (indoor or outdoor, based on LED diagnostics). For UA errors,
verify both units are on the same electrical circuit or at minimum the
same phase and voltage.

# Estimated repair time
0.5–1.5 hours for wiring repair or terminal correction. 1–3 hours if
PCB replacement is required.

# What to check first
Terminal connections at both indoor and outdoor unit boards. Loose
connections are the single most common cause and take 2 minutes to
inspect and tighten.

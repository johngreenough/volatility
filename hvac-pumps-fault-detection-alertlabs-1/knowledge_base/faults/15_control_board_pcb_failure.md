---
fault: "Control board / PCB failure"
severity: high
typical_lead_time_days: 0-7
symptoms_features:
  - systemStatus_offline
  - errorCode_present
  - electricCurrent_max_low
  - compressorRunTime_max_low
tools_required:
  - Multimeter (AC/DC voltage, resistance)
  - Manufacturer-specific service checker or diagnostic tool
  - Replacement PCB (indoor or outdoor, matched to model)
  - Anti-static wrist strap
  - Small screwdriver set
  - Wire terminal crimper
related_faults:
  - "Thermostat or temperature sensor malfunction"
  - "Compressor locked rotor / failure to start"
  - "Signal transmission error"
---

# Description
The printed circuit board (PCB) controls all electronic functions of the
HVAC unit — sensor reading, relay/contactor switching, inverter drive,
fan speed control, and safety shutdown logic. PCB failure can manifest as
a complete system shutdown, erratic operation, false error codes, or
failure to respond to thermostat calls. On Daikin units, error A1
(indoor PCB abnormality) and E1 (outdoor PCB abnormality) indicate the
microcomputer has detected an internal fault that prevents normal
operation. The system checks internal circuit function and halts if
settings cannot be initialized.

# Sensor signature
- **systemStatus offline** — the unit does not respond to commands.
- **errorCode displayed** on the thermostat, LED panel, or remote
  controller (Daikin A1 or E1).
- **All sensor readings may be absent or frozen** — the PCB is not
  processing inputs.
- **No current draw on compressor or fan circuits** despite a call
  for heating or cooling.
- Alternatively, **erratic behavior**: fans running at wrong speed,
  relays chattering, display flickering.

# Common causes
- Power surge or lightning strike damaging voltage regulators or
  capacitors on the board.
- Moisture ingress corroding traces or shorting components.
- Insect or pest infestation (ants bridging low-voltage traces is
  surprisingly common in outdoor units).
- Component aging — electrolytic capacitors on the board dry out over
  10–15 years.
- Improper voltage supply (sustained overvoltage or undervoltage).
- Incompatible indoor/outdoor unit pairing generating bus errors.
- On Daikin units: wrong models interconnected, connector disconnection,
  or power supply voltage reduction.

# Diagnostic steps
1. Record the error code displayed on the unit or thermostat.
2. Power-cycle the unit (disconnect for 30 seconds, reconnect). If the
   error clears and the unit operates normally, the fault may have been
   transient (power surge). Monitor for recurrence.
3. Check supply voltage at the PCB input — must be within rated range.
4. Inspect the PCB visually: look for burnt components, swollen
   capacitors, corroded traces, scorch marks, or insect debris.
5. Check all connectors on the PCB — disconnect and reconnect each
   to ensure solid contact (Daikin A1 diagnostic tree starts here).
6. If the error persists after power cycle and connector reseating,
   the PCB is faulty.
7. On Daikin: verify the indoor-outdoor unit combination is compatible
   before replacing the PCB — incompatible pairing triggers A1.

# Common fix
Replace the faulty PCB with a manufacturer-matched replacement. Transfer
any DIP switch settings or jumper configurations from the old board.
After installation, power cycle and verify all functions: compressor
start, fan operation in all speeds, mode switching, and sensor readings.
If the PCB failure was caused by a power surge, install a surge protector
at the disconnect to prevent recurrence.

# Estimated repair time
1–3 hours including diagnosis, board replacement, configuration, and
verification.

# What to check first
Error code, power cycle, and visual inspection of the board. Many
"PCB failures" are actually loose connectors or transient power events
that clear with a reset.

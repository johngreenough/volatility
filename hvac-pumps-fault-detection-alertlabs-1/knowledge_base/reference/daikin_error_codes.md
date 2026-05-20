---
document_type: error_code_reference
applies_to: "Daikin FTXS-L / FDXS-L Inverter Pair (RXS/RKS outdoor units)"
source_references:
  - "Daikin Service Manual SiUS091133 — Part 6 Service Diagnosis"
---

# Daikin Inverter Pair Error Code Quick Reference

## How to Read Error Codes
Error codes display on the remote controller LCD. Some codes only display
when a system-down (complete shutdown) occurs. LED blink patterns on the
indoor and outdoor unit PCBs provide additional diagnostic information
(refer to service manual Section 6.1 for LED blink tables).

## Error Code Table

| Code | System    | Description                                      | Severity | KB Fault File              |
|------|-----------|--------------------------------------------------|----------|----------------------------|
| 00   | —         | Normal operation                                 | —        | —                          |
| U0   | System    | Refrigerant shortage                             | Medium   | 01_low_refrigerant_charge  |
| U2   | System    | Low-voltage or over-voltage detection             | Medium   | —                          |
| U4   | System    | Signal transmission error (indoor ↔ outdoor)      | Medium   | —                          |
| UA   | System    | Unspecified voltage (indoor ↔ outdoor)             | Medium   | —                          |
| A1   | Indoor    | Indoor unit PCB abnormality                       | High     | 15_control_board_pcb_failure|
| A5   | Indoor    | Freeze-up protection or heating peak-cut control  | Medium   | 05_evaporator_coil_freezeup|
| A6   | Indoor    | Fan motor or related abnormality (DC: FTXS / AC: FDXS) | High | 08_indoor_blower_motor_failure |
| C4   | Indoor    | Indoor heat exchanger thermistor abnormality       | Low      | 12_thermostat_sensor_malfunction |
| C9   | Indoor    | Room temperature thermistor abnormality             | Low      | 12_thermostat_sensor_malfunction |
| E1   | Outdoor   | Outdoor unit PCB abnormality                       | High     | 15_control_board_pcb_failure|
| E5   | Outdoor   | OL activation (compressor overload)                | High     | 11_compressor_overload_overcurrent |
| E6   | Outdoor   | Compressor lock                                    | Critical | 13_compressor_locked_rotor |
| E7   | Outdoor   | DC fan lock (outdoor fan motor)                    | High     | 06_condenser_fan_motor_failure |
| E8   | Outdoor   | Input overcurrent detection                        | High     | 11_compressor_overload_overcurrent |
| EA   | Outdoor   | Four-way valve abnormality                         | High     | 09_reversing_valve_bypass  |
| F3   | Outdoor   | Discharge pipe temperature control                 | High     | 14_high_discharge_temperature |
| F6   | Outdoor   | High pressure control in cooling                   | High     | 14_high_discharge_temperature |
| H0   | Outdoor   | Compressor system sensor abnormality               | Medium   | —                          |
| H6   | Outdoor   | Position sensor abnormality                        | Medium   | —                          |
| H8   | Outdoor   | DC voltage / current sensor abnormality (09/12)    | Medium   | —                          |
| H9   | Outdoor   | Outdoor temperature thermistor abnormality          | Low      | 12_thermostat_sensor_malfunction |
| J3   | Outdoor   | Discharge pipe thermistor abnormality               | Low      | 12_thermostat_sensor_malfunction |
| J6   | Outdoor   | Outdoor heat exchanger thermistor abnormality        | Low      | 12_thermostat_sensor_malfunction |
| L3   | Outdoor   | Electrical box temperature rise                     | High     | —                          |
| L4   | Outdoor   | Radiation fin temperature rise                      | High     | —                          |
| L5   | Outdoor   | Output overcurrent detection                        | High     | 11_compressor_overload_overcurrent |
| P4   | Outdoor   | Radiation fin thermistor abnormality                | Low      | —                          |
| U7   | Outdoor   | Signal transmission error on outdoor PCB (24/30/36) | Medium   | —                          |

## General Troubleshooting Sequence (All Codes)

1. Record the error code before resetting.
2. Power-cycle the unit (disconnect 30 seconds, reconnect).
3. If the error clears and does not return, it was likely transient
   (power surge, momentary sensor glitch). Monitor for recurrence.
4. If the error returns immediately on restart, follow the diagnostic
   tree in the corresponding fault file or the Daikin service manual.
5. Always check connector seating and power supply voltage before
   replacing PCBs — loose connectors and voltage anomalies account
   for a large share of false error codes.

## Thermistor Characteristic Verification

When troubleshooting thermistor-related codes (C4, C9, H9, J3, J6, P4),
disconnect the thermistor and measure its resistance with a multimeter.
Compare to the manufacturer's characteristic chart for the measured
ambient temperature. A reading outside the expected range at the known
temperature confirms a faulty thermistor.

Typical NTC thermistor behavior:
- Resistance decreases as temperature increases.
- At 77°F (25°C), resistance is typically 10 kΩ (exact value depends
  on the specific sensor part number).
- A thermistor reading "open" (infinite resistance) or "shorted"
  (~0 ohms) is definitively failed.

## Freeze-Up Protection (A5) Decision Points

The A5 code activates when indoor heat exchanger temperature drops below
0°C (32°F) during cooling, or rises above 60–65°C (140–149°F) during
heating. Before replacing parts, check:

1. Air passage — is there a short circuit (supply air recirculating)?
2. Air filter — is it clogged?
3. Indoor heat exchanger — is it dirty?
4. Thermistor — does it conform to the characteristic chart?
5. Only if all above check out: replace the indoor unit PCB.

## Fan Motor Diagnostics (A6) — DC vs. AC

**FTXS Series (DC Motor):**
- Check motor power supply: 310–340 VDC
- Check motor control voltage: 15 VDC
- Check rotation command: 1–5 VDC
- Check rotation pulse output from motor
- If voltages present but no rotation → replace motor
- If voltages missing → replace indoor PCB

**FDXS Series (AC Motor):**
- Start operation and check if fan rotates
- If no rotation: turn off, spin by hand — if not smooth, replace motor
- If smooth by hand: check motor voltage at terminals
- Check Hall IC output
- Based on results: replace motor, PCB, or both

## Compressor Lock (E6) vs. Overload (E5)

- **E6 (Lock):** Compressor fails to establish rotation. Check for
  mechanical seizure, high pressure differential, or IPM failure.
  A hard-start kit may resolve aging-compressor startup issues.
- **E5 (Overload):** Compressor runs but draws excessive current.
  Check for high head pressure, dirty condenser, overcharge, weak
  capacitor, or winding degradation.

## Additional Cross-References (Expanded Fault Files)

| Code | KB Fault File (Expanded)              |
|------|---------------------------------------|
| U2   | 22_supply_voltage_abnormality         |
| U4   | 21_signal_transmission_error          |
| UA   | 21_signal_transmission_error          |
| U7   | 21_signal_transmission_error          |
| L3   | 25_electronics_overheating            |
| L4   | 25_electronics_overheating            |
| P4   | 25_electronics_overheating            |

---
document_type: troubleshooting_methodology
source_references:
  - "HVAC Controls O&M Ch.12 — Troubleshooting ATC Systems"
  - "HVAC Controls O&M Ch.10 — Control System Checkout Procedures"
  - "HVAC Handbook Ch.13 — AC Equipment Maintenance"
  - "Daikin Service Manual Part 6 — Service Diagnosis"
---

# HVAC Troubleshooting Methodology

## The Z-to-A Approach

The HVAC Controls O&M manual recommends the "Z to A" approach to
troubleshooting: start at the END of the process (the controlled output)
and work BACKWARD toward the beginning (the sensor/thermostat). This
avoids the common mistake of blaming the thermostat for what is actually
an HVAC system problem.

### Why Z-to-A Works

Comfort complaints are usually reported as "thermostat" complaints, and
the natural instinct is to start at the thermostat and work forward. This
leads to wasted time adjusting controls when the real problem is in the
mechanical system. The Z-to-A approach forces the technician to verify
that the mechanical system is actually responding before investigating
the control system.

### The Z-to-A Sequence

**Step 1 — Check the controlled output (Z)**
Is the system actually heating or cooling?
- Measure supply air temperature or water temperature at the output.
- If the system IS producing the expected output but the space is not
  comfortable, the problem is in the distribution, load calculation,
  or building envelope — not the equipment or controls.

**Step 2 — Check the controlled device**
Is the valve/damper/relay in the correct position?
- If the controlled device (chilled water valve, gas valve, DX
  solenoid, damper) is properly positioned for the current demand but
  the output is wrong, the problem is an HVAC system problem (failed
  compressor, empty boiler, broken belt, etc.).
- If the controlled device is NOT in the correct position, proceed
  to Step 3.

**Step 3 — Check the controller output**
Is the controller sending the correct signal to the controlled device?
- Measure the controller output signal (pneumatic branch pressure,
  voltage, or digital command).
- Compare to the setup characteristics of the controlled device.
- If the controller output IS calling for the correct action but the
  device doesn't respond, the problem is a controlled device
  malfunction (stuck valve, failed actuator, seized damper).
- If the controller output is NOT calling for the correct action,
  proceed to Step 4.

**Step 4 — Check the sensor (A)**
Is the sensor reading accurately?
- Compare the sensor output to an independent reference instrument.
- If the sensor output IS correct for the actual conditions, the
  problem is in the controller logic (setpoint, programming, PID
  tuning).
- If the sensor output is NOT correct, the problem is a sensor
  failure — replace or recalibrate.

---

## Differentiating HVAC Problems from Control Problems

An HVAC system problem appears as a system overload even though the
temperatures of the cooling and heating mediums are normal. This is
straightforward to differentiate because medium temperatures are easy
to measure.

A control system problem adversely affects HVAC system operation. Common
examples:
- Economizer cycle malfunction causing sudden introduction of large
  quantities of outside air, leading to coil freeze-ups.
- Safety control malfunction limiting boiler or chiller output,
  causing insufficient heating or cooling.

Both can be resolved by following the Z-to-A approach.

---

## Receiving and Documenting Comfort Complaints

### Put It In Writing
All comfort-related complaints should be documented in writing, including:
- **Where:** specific room, zone, floor, or area.
- **When:** time of day, day of week, relationship to weather or
  occupancy.
- **What:** "too hot," "too cold," "too humid," "too dry," "too
  drafty," "stuffy," or "smelly."
- **Duration:** constant, intermittent, recent onset, or chronic.

### Common Causes Beyond Equipment Failure
- **Mean radiant temperature:** In buildings with large glass areas or
  floors over parking decks, occupants may feel uncomfortable even
  when air temperature is correct due to radiant heat gain/loss
  through surfaces.
- **Air distribution:** Supply air not reaching the complaint area due
  to closed dampers, disconnected ductwork, or balancing issues.
- **Occupant load changes:** More people, equipment, or lighting than
  originally designed for.
- **Building envelope changes:** New windows, added insulation, or
  removed insulation changing the load profile.

---

## Systematic Fault Diagnosis Framework

### Phase 1: Gather Information
1. Record any error codes displayed.
2. Note the operating mode (heating, cooling, auto, off).
3. Record outdoor and indoor temperatures.
4. Ask when the problem started and whether anything changed.
5. Review maintenance history — when was the last service?

### Phase 2: Non-Invasive Checks
1. Verify the thermostat setting and mode.
2. Measure supply air temperature at the register.
3. Listen to the outdoor unit — is the compressor running? Is the
   fan running?
4. Check the indoor air filter condition.
5. Look at the condensing unit — is the coil visibly dirty? Is there
   ice on the lines?
6. Check the electrical disconnect — is power available?

### Phase 3: Instrumented Diagnosis
1. Connect refrigerant gauges — record suction and discharge pressures.
2. Measure superheat (suction line temperature minus saturation
   temperature at suction pressure).
3. Measure subcooling (saturation temperature at discharge pressure
   minus liquid line temperature).
4. Measure compressor amperage and compare to nameplate RLA.
5. Measure supply voltage at the equipment.
6. Calculate compression ratio.

### Phase 4: Root Cause Isolation

Use the measured values to narrow to a specific fault:

| Symptom Pattern                          | Most Likely Fault                        |
|------------------------------------------|------------------------------------------|
| Both pressures low, high superheat       | Low refrigerant charge                   |
| High-side high, current high, coil dirty | Dirty condenser coil                     |
| High-side high, high subcooling          | Refrigerant overcharge                   |
| Low airflow, coil icing                  | Dirty filter / evaporator / blower issue |
| Narrow pressure differential             | Compressor mechanical wear               |
| Current spike then trip                  | Compressor locked rotor                  |
| Current high, voltage low                | Supply voltage problem                   |
| Discharge temp >225°F                    | High discharge temp (multiple causes)    |
| No response to thermostat call           | Contactor, PCB, or wiring fault          |
| Erratic operation                        | Sensor malfunction or PCB fault          |
| Uniform temp across reversing valve      | Reversing valve bypass                   |
| Water at air handler, no drain flow      | Condensate drain blockage                |

### Phase 5: Repair and Verify
1. Perform the repair addressing the root cause identified.
2. Restore the system to operation.
3. Re-measure all Phase 3 parameters and compare to baseline.
4. Verify the complaint condition is resolved.
5. Document the findings, repair, and verification in the service
   record.

---

## Control System Instrumentation for Troubleshooting

### Temperature Measurements
- Pneumatic systems with transmitters: use a pressure gauge calibrated
  in both psig and °F. Cross-check with a digital thermometer.
- Electronic systems with resistance elements: disconnect one wire,
  read resistance, and look up the temperature on the element's
  temperature-resistance table.
- Digital thermometers with 0.1°F divisions are preferred for chilled
  water temperature differentials and superheat calculations.

### Humidity Measurements
- Pneumatic systems: same method as temperature (calibrated gauge).
- Electronic systems: often require a specific meter type matched to
  the sensor's operating principle (5V square wave, etc.).
- Field verification requires a recently calibrated psychrometer —
  do not attempt humidity calibration without proper reference
  instruments.

### Pressure Measurements
- Pneumatic systems: gauges calibrated in the sensed variable (inches
  w.g. for air, psi or feet of head for hydronic).
- Hydronic flow rates: use portable differential pressure meters across
  calibrated resistance elements (orifice plates, calibrated cocks).
  Look up the corresponding GPM from the manufacturer's table.
- Access to piping: use Pete's Plugs or gauge cocks. Hollow needle
  access is available through P&T measuring stations.

---

## Troubleshooting Decision Priority

When multiple symptoms are present, troubleshoot in this order:

1. **Safety issues first:** refrigerant leaks, electrical hazards,
   water damage, CO concerns.
2. **Airflow:** filter, blower, ductwork — the cheapest fixes with
   the broadest impact.
3. **Electrical:** supply voltage, capacitors, contactors — moderate
   cost, common failures.
4. **Refrigerant circuit:** charge, metering device, reversing valve
   — requires recovery equipment and more time.
5. **Compressor/major components:** the diagnosis of exclusion after
   all cheaper causes are ruled out.

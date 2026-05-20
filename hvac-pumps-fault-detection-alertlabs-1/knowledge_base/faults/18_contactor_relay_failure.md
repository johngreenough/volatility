---
fault: "Contactor or relay failure"
severity: medium
typical_lead_time_days: 0-14
symptoms_features:
  - compressorRunTime_max_low
  - electricCurrent_max_low
  - outdoorUnitPower_max_low
  - systemStatus_offline
tools_required:
  - Multimeter (AC voltage, resistance)
  - Clamp meter
  - Contact cleaner spray
  - Replacement contactor (matched voltage and amperage rating)
  - Insulated screwdriver
related_faults:
  - "Compressor locked rotor / failure to start"
  - "Compressor electrical overload / overcurrent trip"
  - "Control board / PCB failure"
---

# Description
The contactor is an electrically operated switch that connects line
voltage to the compressor and condenser fan motor when the thermostat
calls for cooling or heating. Contactors fail in two modes: open (pitted
or burned contacts that won't carry current) or welded (contacts fused
shut, keeping the compressor running continuously). The HVAC Handbook
recommends monthly inspection of contactors with attention to arcing,
and the motor maintenance chapter notes that improperly maintained
starters cause frequent belt replacements and equipment failures.

# Sensor signature
**Failed open (won't close):**
- **compressorRunTime zero** — no response to thermostat call.
- **electricCurrent at zero** on compressor and condenser fan circuits.
- **outdoorUnitPower at zero** — outdoor unit completely inactive.
- Indoor blower may still run (powered from a separate circuit).

**Failed closed (welded shut):**
- **compressor runs continuously** regardless of thermostat setting.
- **Room temperature drops well below** (cooling) or rises well above
  (heating) setpoint.
- **System does not respond to off commands** from the thermostat.

# Common causes
- Normal wear from arcing during contact closure (thousands of cycles
  over years of operation).
- Undervoltage causing excessive arcing during closure.
- Insect or debris contamination preventing contact closure.
- Coil failure (open or shorted coil winding) preventing the contactor
  from energizing.
- Low-voltage control signal failure (transformer, thermostat wiring).

# Diagnostic steps
1. Verify the thermostat is calling for heating/cooling (24V signal
   present at the outdoor unit terminal board).
2. Listen for the contactor — you should hear a distinct "click" when
   the thermostat calls. No click = coil not energizing or coil failure.
3. Measure 24V across the contactor coil terminals. If 24V is present
   but the contactor does not close, the coil is failed.
4. With the contactor closed (or manually pressed in), measure voltage
   on the load side of each pole. Line voltage should pass through. If
   voltage is present on the line side but not the load side, the
   contacts are pitted or burned open.
5. Visually inspect the contact surfaces — severe pitting, discoloration,
   or carbon buildup confirms wear.
6. For welded contacts: attempt to pull the contactor open by hand with
   the power off. If it resists, the contacts are fused.

# Common fix
Replace the contactor with a matched unit (same coil voltage, same or
higher contact amperage rating). Do not file or sand contact surfaces —
this removes the silver plating and accelerates future wear. If the
contactor failure was caused by undervoltage, investigate and correct
the supply voltage issue to prevent recurrence.

# Estimated repair time
0.5–1 hour including diagnosis and replacement.

# What to check first
Listen for the click and measure 24V at the coil. These two checks
take 30 seconds and identify whether the problem is the contactor coil,
the control signal, or the contacts.

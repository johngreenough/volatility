---
fault: "Evaporator coil freeze-up"
severity: medium
typical_lead_time_days: 1-7
symptoms_features:
  - indoorCoilTemp_min_low
  - vaporLinePressure_max_low
  - vaporLineTemp_max_low
  - airflowRate_max_low
  - electricCurrent_max_low
tools_required:
  - Digital thermometer with pipe clamp probe
  - Refrigerant gauge manifold
  - Anemometer or manometer for airflow verification
  - Replacement air filters (if clogged)
  - Fin comb
related_faults:
  - "Low refrigerant charge / slow leak"
  - "Dirty / restricted evaporator coil"
  - "Blower motor failure"
  - "TXV or metering device malfunction"
---

# Description
Ice forms on the evaporator coil when the coil surface temperature drops
below the dew point of the passing air and then below 32°F. The ice layer
insulates the coil further, accelerating the freeze cycle until airflow is
blocked entirely. The unit may short-cycle on low-pressure safety or
freeze-up protection (Daikin error A5 triggers when indoor heat exchanger
temperature falls below 0°C / 32°F during cooling). Left unchecked, liquid
refrigerant can slug back to the compressor.

# Sensor signature
- **indoorCoilTemp dropping below 32°F** is the primary trigger.
- **vaporLinePressure low** — reduced heat absorption drives suction
  pressure down.
- **airflowRate reduced** — ice physically blocks the coil face.
- **electricCurrent slightly low** — compressor sees reduced load from
  low suction pressure.
- On inverter units, the compressor may ramp to maximum frequency
  trying to satisfy demand, then trip on protection.

# Common causes
- Insufficient airflow: clogged air filter (most common), collapsed
  ductwork, undersized return, closed registers.
- Low refrigerant charge causing suction pressure to drop below the
  freezing threshold.
- Defective or stuck-closed TXV / electronic expansion valve flooding
  the evaporator unevenly.
- Blower motor running at reduced speed (failing capacitor, dirty
  squirrel cage, incorrect fan speed tap).
- Short-circuited air — supply air recirculating directly into return
  without passing through the conditioned space.

# Diagnostic steps
1. De-energize the unit and allow the coil to thaw completely (run fan
   only if the control allows).
2. Inspect and replace the air filter if dirty.
3. Measure airflow across the coil with an anemometer or by measuring
   static pressure drop — compare to manufacturer's specification.
4. Check the blower wheel for dirt buildup and motor for correct speed.
5. Once thawed, restart and measure suction pressure and superheat. If
   suction pressure is still low with clean filters and good airflow,
   investigate refrigerant charge or metering device.
6. On Daikin inverter units, check the indoor heat exchanger thermistor
   against the characteristic chart to rule out a false reading.

# Common fix
In most cases the root cause is restricted airflow — replace filters,
clean the blower wheel, verify ductwork integrity. If airflow is verified
good, investigate charge level and metering device. For recurring freeze-up
on Daikin units with error A5, also check for short-circuited air paths
and confirm the indoor heat exchanger thermistor reads accurately.

# Estimated repair time
0.5–2 hours for airflow-related causes (filter, blower cleaning). 2–4
hours if the root cause is refrigerant charge or metering device.

# What to check first
Air filter condition and blower wheel cleanliness — these account for
the majority of freeze-up calls and cost nothing but a filter to fix.

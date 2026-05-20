---
fault: "Outdoor unit electronics overheating (electrical box / heat sink)"
severity: high
typical_lead_time_days: 0-7
symptoms_features:
  - outdoorUnitPower_max_high
  - errorCode_present
  - compressorRunTime_max_low
  - ambientTemp_max_high
tools_required:
  - Digital thermometer with contact probe
  - Multimeter
  - Compressed air or vacuum for cleaning
  - Replacement outdoor fan motor (if failed)
  - Thermal paste (for heat sink reseating)
related_faults:
  - "Condenser fan motor failure"
  - "Control board / PCB failure"
  - "Dirty / restricted condenser coil"
---

# Description
Inverter-driven outdoor units contain power electronics (IPM — Intelligent
Power Module, transistors, rectifiers) that generate significant heat
during operation. These components are cooled by heat sinks, which in
turn rely on condenser fan airflow for heat dissipation. When the
electrical box or heat sink temperature exceeds protection thresholds,
the system reduces compressor frequency or shuts down to prevent
component damage. On Daikin units, error L3 indicates electrical box
temperature rise, L4 indicates radiation fin (heat sink) temperature
rise, and P4 indicates the radiation fin thermistor itself has failed.

# Sensor signature
- **errorCode L3 or L4** on Daikin inverter units.
- **compressorRunTime reduced** or system shuts down during high-load,
  high-ambient conditions.
- **outdoorUnitPower elevated** before protection activates — the
  inverter is working at or near maximum output.
- **ambientTemp high** — symptoms typically appear on the hottest
  days of the year when cooling demand is greatest.
- May be intermittent — clears when ambient drops, returns when
  ambient rises.

# Common causes
- Restricted airflow through the outdoor unit — dirty condenser coil,
  debris around the unit, or vegetation encroachment reducing
  clearance.
- Condenser fan motor failure or running at reduced speed — heat sink
  airflow depends on the condenser fan.
- Direct solar radiation on the outdoor unit with inadequate clearance.
- Dust or insect debris accumulation inside the electrical box,
  insulating power components.
- Failed or degraded thermal paste between the power module and heat
  sink.
- Heat sink fin blockage (internal to the unit — spiders, wasps, or
  debris between fins).
- Operating beyond design conditions (ambient >115°F / 46°C for most
  residential units).

# Diagnostic steps
1. Check ambient temperature and outdoor unit placement — is the unit
   in direct sun with restricted clearance?
2. Verify the condenser fan is running at full speed. A slow or
   stopped fan directly causes electronics overheating.
3. Inspect the condenser coil for blockage — a dirty coil reduces
   airflow over both the coil and the heat sink.
4. Open the electrical box and inspect for dust accumulation, insect
   nests, or debris on power components and heat sinks.
5. Check the radiation fin thermistor (Daikin P4 fault) — disconnect
   and measure resistance against the characteristic chart.
6. Measure the heat sink temperature with a contact probe during
   operation — compare to the manufacturer's protection threshold.
7. Verify there is adequate clearance around the outdoor unit (minimum
   12–24 inches on sides, 48 inches above, per manufacturer specs).

# Common fix
Clean the condenser coil and the heat sink fins. Clear any debris from
inside the electrical box. Ensure the condenser fan is running at full
speed. Improve outdoor unit placement if possible — provide shade
without restricting airflow, maintain required clearances. If thermal
paste is degraded (dried, cracked, or missing), clean and reapply
between the power module and heat sink. Replace the radiation fin
thermistor if it is reading inaccurately (P4 code).

# Estimated repair time
1–2 hours for cleaning and airflow restoration. 2–3 hours if heat
sink reseating or fan motor replacement is required.

# What to check first
Condenser fan operation and coil cleanliness. If the fan is running
and the coil is clean, open the electrical box and inspect for debris
buildup on the heat sink.

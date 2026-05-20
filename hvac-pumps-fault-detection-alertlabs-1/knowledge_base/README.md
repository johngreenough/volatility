---
document_type: index
version: 1.0
total_fault_entries: 27
source_documents:
  - "HVAC Handbook of Heating, Ventilation and Air Conditioning (Vedavarz et al., 2007) — 964 pages"
  - "HVAC Controls Operation & Maintenance, 3rd Ed. (Gupton) — 355 pages"
  - "Daikin Inverter Pair FTXS/FDXS Service Manual (SiUS091133) — 414 pages"
---

# HVAC Fault & Maintenance Knowledge Base

## Overview

This knowledge base covers common HVAC system faults, maintenance
procedures, diagnostic tools, and troubleshooting methodology. Each fault
entry follows a standardized template with YAML frontmatter (severity,
lead time, sensor signatures, tools, related faults) and markdown sections
(description, sensor signature, common causes, diagnostic steps, common
fix, estimated repair time, and what to check first).

---

## Fault Entries (faults/)

### Refrigerant Circuit Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 01 | 01_low_refrigerant_charge.md | Low refrigerant charge / slow leak | Medium |
| 10 | 10_refrigerant_overcharge.md | Refrigerant overcharge | Medium |
| 07 | 07_txv_metering_device_malfunction.md | TXV or metering device malfunction | Medium |
| 14 | 14_high_discharge_temperature.md | High compressor discharge temperature | High |

### Compressor Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 04 | 04_compressor_mechanical_wear.md | Compressor mechanical wear (valve/scroll/bearing) | High |
| 11 | 11_compressor_overload_overcurrent.md | Compressor electrical overload / overcurrent | High |
| 13 | 13_compressor_locked_rotor.md | Compressor locked rotor / failure to start | Critical |

### Heat Exchanger Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 02 | 02_dirty_condenser_coil.md | Dirty / restricted condenser coil | Low |
| 05 | 05_evaporator_coil_freezeup.md | Evaporator coil freeze-up | Medium |
| 16 | 16_dirty_evaporator_coil.md | Dirty / restricted evaporator coil | Low |

### Motor and Fan Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 03 | 03_capacitor_degradation.md | Run capacitor degradation | Medium |
| 06 | 06_condenser_fan_motor_failure.md | Condenser fan motor failure | High |
| 08 | 08_indoor_blower_motor_failure.md | Indoor blower motor failure or degradation | High |

### Controls and Electrical Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 12 | 12_thermostat_sensor_malfunction.md | Thermostat or temperature sensor malfunction | Low |
| 15 | 15_control_board_pcb_failure.md | Control board / PCB failure | High |
| 18 | 18_contactor_relay_failure.md | Contactor or relay failure | Medium |

### Heat Pump Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 09 | 09_reversing_valve_bypass.md | Reversing valve internal bypass | High |
| 20 | 20_defrost_system_failure.md | Heat pump defrost system failure | Medium |

### Distribution Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 17 | 17_condensate_drain_blockage.md | Condensate drain blockage | Low |
| 19 | 19_ductwork_leakage_insulation.md | Ductwork air leakage or insulation failure | Low |

### Communication and Electrical Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 21 | 21_signal_transmission_error.md | Signal transmission error (indoor-outdoor) | Medium |
| 22 | 22_supply_voltage_abnormality.md | Supply voltage abnormality (low/over-voltage) | Medium |

### Refrigerant System Faults (Additional)
| # | File | Fault | Severity |
|---|------|-------|----------|
| 23 | 23_non_condensables_in_system.md | Non-condensables (air) in refrigerant system | Medium |
| 24 | 24_liquid_floodback_slugging.md | Liquid floodback / compressor slugging | High |

### Inverter Electronics Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 25 | 25_electronics_overheating.md | Outdoor unit electronics overheating | High |

### Air-Side Controls Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 26 | 26_economizer_damper_malfunction.md | Economizer / outdoor air damper malfunction | Medium |

### Mechanical Drive Faults
| # | File | Fault | Severity |
|---|------|-------|----------|
| 27 | 27_belt_drive_failure.md | Belt drive failure or degradation | Medium |

---

## Maintenance (maintenance/)

| File | Description |
|------|-------------|
| maintenance_schedule.md | Comprehensive PM schedule (daily/monthly/quarterly/semi-annual/annual) with estimated time per task |

---

## Reference Documents (reference/)

| File | Description |
|------|-------------|
| tools_and_instruments.md | Complete guide to HVAC diagnostic tools: temperature, pressure, airflow, electrical, refrigerant service, and specialty tools |
| daikin_error_codes.md | Quick-reference table for all Daikin FTXS/FDXS error codes with cross-references to fault files and diagnostic decision points |
| troubleshooting_methodology.md | The Z-to-A troubleshooting approach, systematic fault diagnosis framework, symptom-to-fault mapping table, and diagnostic priority ordering |

---

## Severity Definitions

| Level    | Definition |
|----------|------------|
| Critical | Immediate equipment damage risk. System should be shut down until repaired. |
| High     | Significant performance loss or risk of secondary damage. Repair within days. |
| Medium   | Degraded performance or efficiency. Repair within weeks. |
| Low      | Minor efficiency loss or cosmetic issue. Address at next scheduled maintenance. |

---

## Template Format

Each fault file uses this structure:

```yaml
---
fault: "Descriptive name"
severity: low | medium | high | critical
typical_lead_time_days: min-max
symptoms_features:
  - sensorMetric_direction
tools_required:
  - Tool name
related_faults:
  - "Related fault name"
---
```

Followed by markdown sections:
- **# Description** — what the fault is and how it manifests
- **# Sensor signature** — which sensor readings change and how
- **# Common causes** — why this fault occurs
- **# Diagnostic steps** — ordered procedure to confirm the fault
- **# Common fix** — how to repair it
- **# Estimated repair time** — typical labor hours
- **# What to check first** — the single quickest check to confirm or rule out

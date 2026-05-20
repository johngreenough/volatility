---
fault: "Liquid floodback / compressor slugging"
severity: high
typical_lead_time_days: 1-14
symptoms_features:
  - vaporLineTemp_max_low
  - compressorDischargeTemp_max_low
  - electricCurrent_max_high
  - compressorCrankcaseTemp_max_low
  - actualCompressorRPM_max_low
tools_required:
  - Refrigerant gauge manifold
  - Digital thermometer with pipe clamp probes
  - Clamp meter (true-RMS)
  - Superheat/subcooling calculator
  - Compressor crankcase heater (for installation if missing)
related_faults:
  - "Compressor mechanical wear"
  - "TXV or metering device malfunction"
  - "Refrigerant overcharge"
---

# Description
Liquid floodback occurs when liquid refrigerant returns to the compressor
through the suction line instead of fully evaporating in the evaporator.
Because liquids are incompressible, liquid slugging causes extreme
mechanical stress on compressor valves, scrolls, pistons, and connecting
rods. Repeated slugging erodes valve plates, cracks scrolls, and washes
oil from bearing surfaces, leading to premature compressor failure. The
HVAC Handbook notes that repeated liquid floodback eroding valve plates
is a primary cause of compressor mechanical wear, and that oil dilution
from refrigerant migration causes loss of lubrication.

# Sensor signature
- **vaporLineTemp abnormally low** — liquid refrigerant at the suction
  line means near-zero or negative superheat.
- **compressorDischargeTemp lower than expected** — liquid entering
  the compressor absorbs compression heat.
- **electricCurrent spikes** during slugging events as the compressor
  strains against incompressible liquid.
- **compressorCrankcaseTemp cold** — liquid refrigerant migrating to
  the crankcase during off-cycles keeps it abnormally cold.
- **Audible symptoms**: knocking, clanking, or liquid gurgling sounds
  from the compressor, especially on startup.
- Frost or sweating on the compressor shell extending beyond the
  normal suction line frost point.

# Common causes
- TXV or EEV stuck open or oversized, overfeeding the evaporator.
- Refrigerant overcharge — excess liquid backs up through the
  evaporator and into the suction line.
- Sudden load reduction — a sharp decrease in indoor load (e.g.,
  occupancy drops, lights turn off) causes the evaporator to flood
  before the metering device can respond.
- Refrigerant migration during off-cycles — liquid refrigerant
  migrates to the coldest point in the system, often the compressor
  crankcase, then slugs on startup.
- Improper suction line piping — missing or inadequate suction line
  trap on a vertical riser allows liquid to drain back.
- Defrost cycle on heat pumps — rapid mode switching can send liquid
  to the compressor momentarily.

# Diagnostic steps
1. Measure superheat at the suction line near the compressor during
   steady-state operation. Superheat below 5°F indicates flooding.
   Zero or negative superheat (suction line colder than saturation
   temperature) confirms liquid return.
2. Observe the compressor shell — frost extending down the shell
   below the suction inlet is a visual indicator.
3. Check for audible knocking or liquid sounds, especially in the
   first 30 seconds after startup.
4. Verify the TXV/EEV is functioning properly — check sensing bulb
   position (TXV) or step count (EEV).
5. Check the refrigerant charge against the nameplate.
6. On systems with crankcase heaters: verify the heater is energized
   during off-cycles (measure resistance — typically 30–80 ohms).
   A failed crankcase heater allows refrigerant migration.

# Common fix
Address the root cause: repair or replace a stuck-open metering device,
correct an overcharge, or install a crankcase heater if one is missing
or failed. For refrigerant migration issues, verify the crankcase heater
is functioning and consider adding a pump-down solenoid valve to isolate
the evaporator during off-cycles. If the compressor has already
sustained slug damage (knocking under load, loss of compression ratio),
replacement is required — see compressor mechanical wear.

# Estimated repair time
1–2 hours for metering device or charge correction. 0.5–1 hour for
crankcase heater installation. 4–8 hours if compressor replacement is
needed.

# What to check first
Superheat at the compressor suction line and compressor shell frost
pattern. Zero superheat with frost extending down the compressor shell
is definitive for liquid floodback.

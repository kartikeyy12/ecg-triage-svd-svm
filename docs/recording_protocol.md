# Recording protocol (AD8232 + ESP32)

> For screening and education only. Not a medical device. Your recordings stay on your machine
> (`data/own/` is git-ignored). Never overwrite a raw file; every session gets a new folder.

## Safety (read first)
- While electrodes are attached, power the ESP32 from a **battery power bank** or from a laptop that is
  **unplugged from its charger**. Never use a mains-connected charger path while electrodes are on your body.
- Do not use the setup if you have an implanted electronic medical device. Remove the electrodes if the
  skin becomes irritated. Nothing here is medical advice.

## Wiring (confirm against YOUR module's pin labels before connecting anything)
| AD8232 pin | ESP32 pin | Note |
|---|---|---|
| 3.3V | 3V3 | power from the 3.3 V pin, never 5 V |
| GND | GND | |
| OUTPUT | GPIO34 | ADC1 channel (input-only pin) |
| LO+ | GPIO32 | leads-off flag, 1 = off |
| LO- | GPIO33 | leads-off flag, 1 = off |
| SDN | not connected | |

Checklist: [ ] pin labels on my module match the table  [ ] nothing wired to 5 V  [ ] ESP32 USB is on a
battery power bank or an unplugged laptop  [ ] electrodes not yet attached while wiring.

## Electrode placement (Lead II style, approximates MIT-BIH's MLII)
- **RA** (right arm input): right shoulder / below the right clavicle.
- **LA** (left arm input): left lower ribcage or left hip.
- **RL** (right leg, reference): right lower abdomen.
Check the labels on your cable's three clips (RA, LA, RL); do not rely on colours.
Prep: clean and dry the skin (no lotion), shave hair under the pads if needed, press each pad firmly for
a few seconds, avoid pulling the leads. Keep still during calibration; relax your shoulders.

## Sessions
1. **Calibration** (first, every day you record): 60 s, seated, still, normal breathing. Activity name `calib`.
2. **Sessions** of 5 to 30 minutes: seated at rest (`rest`), seated after light activity (`after_activity`,
   e.g. a few flights of stairs, then sit), and seated while talking (`talking`).
Naming: `YYYYMMDD_HHMM_<posture>_<activity>`, e.g. `20261020_1005_seated_calib`.

```bash
# WSL (device attached with usbipd) or Windows (fallback, plain Windows Python + pyserial)
python tools/win_serial_logger.py --list
python tools/win_serial_logger.py --port /dev/ttyUSB0 --session 20261020_1005_seated_calib \
    --posture seated --activity calib --duration 60 --notes "after tea, desk chair"
python scripts/plot_raw.py data/own/20261020_1005_seated_calib
```
On Windows use `--port COM5 --out-root C:\ecg_data`, then copy the session folders into
`data/own/` in WSL. The logger prints samples/s every 5 s: expect about 360. `leads_off` should be 0%
once the pads are on.

## What to check in the first plot
- effective sampling rate close to 360 Hz, few gaps, dt spread of tens of microseconds;
- ADC trace mostly between about 500 and 3500 (flat at 0 or 4095 means clipping or leads off);
- visible repeating heartbeat peaks in the zoom panel. If not: re-prep the skin, check clips, move away
  from mains cables and chargers, stay still.

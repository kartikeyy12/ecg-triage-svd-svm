# Building and flashing the firmware (untested routes are marked)

Build (works on your machine, toolchain already cached): `make firmware`

## Route A: flash from WSL (needs usbipd attach and a USB-serial driver in the WSL kernel)
```bash
ls /dev/ttyUSB* /dev/ttyACM*        # must show a device, see docs/usbipd_wsl2.md
~/pio-venv/bin/pio run -d firmware/ecg_logger -t upload --upload-port /dev/ttyUSB0
python tools/win_serial_logger.py --port /dev/ttyUSB0 --session test_floating --duration 30
```
## Route B: flash from Windows with esptool (untested; use if WSL shows no /dev/tty*)
In WSL, merge the build into one image:
```bash
cd ~/ml_mini/p2_ecg_triage/firmware/ecg_logger/.pio/build/esp32dev
python3 ~/.platformio/packages/tool-esptoolpy/esptool.py --chip esp32 merge_bin -o merged.bin \
  --flash_mode dio --flash_freq 40m --flash_size 4MB \
  0x1000 bootloader.bin 0x8000 partitions.bin \
  0xe000 ~/.platformio/packages/framework-arduinoespressif32/tools/partitions/boot_app0.bin \
  0x10000 firmware.bin
cp merged.bin /mnt/c/Users/karti/Downloads/ecg_merged.bin
```
In Windows PowerShell (find the COM port with `python tools\win_serial_logger.py --list`):
```powershell
pip install esptool pyserial
python -m esptool --chip esp32 --port COM5 --baud 460800 write_flash 0x0 C:\Users\karti\Downloads\ecg_merged.bin
python tools\win_serial_logger.py --port COM5 --session test_floating --duration 30 --out-root C:\ecg_data
```
If flashing fails to connect, hold the BOOT button while it says "Connecting...".

## Bring-up test with only the ESP32 (no AD8232, nothing attached to the body)
Leave GPIO34 unconnected (the reading will wander, which is fine) or jumper it to 3V3 or GND (about 4095
or 0). This checks timing, the header line and the logger on the real board. Run
`python scripts/plot_raw.py data/own/test_floating` and look at `effective_fs_hz`, `dt_std_us`, `n_gaps`.

# ESP32 serial in WSL2 (usbipd-win)

> For screening and education only. Not a medical device.

**Safety first:** while electrodes are on your body, power the ESP32 from a battery power bank or an
unplugged laptop. Never use a mains-connected charger path.

## One-time setup (Windows, PowerShell as Administrator)
```powershell
winget install --interactive --exact dorssel.usbipd-win
wsl --update
```
Close and reopen PowerShell afterwards so `usbipd` is on PATH.

## Each session
Plug the ESP32 in, then in PowerShell **as admin**:
```powershell
usbipd list                              # note the BUSID of the ESP32 (CP210x / CH340 / USB Serial)
usbipd bind --busid <BUSID>              # needed once per device
usbipd attach --wsl --busid <BUSID>      # use --auto-attach to re-attach on replug
```
While attached, Windows can no longer open that COM port. To give it back: `usbipd detach --busid <BUSID>`.

## In WSL (Ubuntu)
```bash
lsusb                                    # the device should be listed
ls /dev/ttyUSB* /dev/ttyACM*             # expect /dev/ttyUSB0 or /dev/ttyACM0
sudo usermod -aG dialout $USER           # once; then run `wsl --shutdown` in PowerShell and reopen Ubuntu
groups                                   # must include dialout
```

## If `lsusb` shows the device but no /dev/tty* appears
Run `dmesg | tail -20`. The stock WSL2 kernel may not include the driver for your board's USB-serial chip
(CP210x or CH340). Fixing that means building a custom WSL kernel, which is not worth it here: use the
fallback `tools/win_serial_logger.py` (M1) in Windows Python and run the analysis in WSL on the CSV file.

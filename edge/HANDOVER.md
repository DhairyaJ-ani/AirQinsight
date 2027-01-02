# Handover: Raspberry Pi 5 air-quality drive rig

Updated 1 January 2027. Replaces the bench-rig handover. Source code: `airquality/` here, deployed to `~/airquality` on the Pi.

## 1. Goal

Drive around and collect photos that carry location, time and gas readings. The same rig later feeds the AirQ Insight drone pipeline .

## 2. Safety rules

- **Never set GPIO 17, 27 or 22 as outputs.** They connect straight to the gas sensor, whose sensitive layer is limited to 8 mW. Inputs only.
- Do not reuse GPIO 2, 3, 17, 22 or 27.
- Never move a wire while the Pi is powered. Shut down, unplug, then change it.
- A gas channel above 3.4 V: shut down. The logger stops itself and turns the pull-ups off in this case.
- One power source at a time. Never combine USB-C power with 5 V into the header.
- No lighter gas and no exhaust-pipe tests. Exhaust CO is dangerous, and strong fumes can damage the sensor.
- In the car, a passenger handles the phone and laptop.

Ask the user before: rebooting, OS upgrades, boot file, network, SSH or firewall changes, deleting data, or exposing anything beyond the local network. Never ask for a password in chat.

## 3. Hardware and wiring

Pi 5 (8 GB) with Active Cooler, Raspberry Pi OS on Debian 13. SSH: `USER@HOST`. `sudo` needs the user's password.

| Part | Connection |
|---|---|
| Camera OV5647 | CAM/DISP 0 |
| SHT21 | I2C `0x40`, pin 1 (3.3 V), pin 6 (GND) |
| ADS1115 | I2C `0x48`, pin 17 (3.3 V), pin 9 (GND), ADDR to pin 20 (GND) |
| MICS-6814 board | pin 2 (5 V), pin 14 (GND) |
| SDA / SCL | pins 3 / 5 |
| CO | GPIO 17 (pin 11) and ADS1115 A0 |
| NO2 | GPIO 27 (pin 13) and ADS1115 A1 |
| NH3 | GPIO 22 (pin 15) and ADS1115 A2 |
| GPS | None fitted. The user's phone supplies location |

Shared signals use hand-soldered three-way splitters. Moving the board caused brief false readings, so secure the wiring before driving.

The gas board has no load resistors. The Pi's internal pull-ups (about 50 kOhm) do that job.

## 4. Test results, 1 January 2027

| Test | Result |
|---|---|
| Power | `throttled=0x0` |
| I2C | `0x40` and `0x48` found |
| SHT21 | 10/10 valid CRC. Not compared with another thermometer |
| Gas wiring | Each GPIO moves only its own channel. User confirmed the board labels |
| Warm-up | 10 minutes, no read errors |
| Incense | CO 2.82 to 0.31 V, NH3 2.77 to 0.42 V, NO2 0.86 to 0.38 V. All recovered within about an hour |
| Pull-ups after reboot | On, via the `gpio=` boot line |
| Logger | 2.00 s median interval. Database intact after a hard kill |
| Photo tagging | Real phone over its hotspot: 53 of 54 readings and 10 of 10 photos tagged, typical accuracy 18 m, indoors and nearly still |

Run `python3 ~/airquality/selftest.py` to repeat the hardware checks. Stop the logger first.

## 5. Software on the Pi

### `~/airquality` (this project)

| File | Purpose |
|---|---|
| `drive.py` | Logger, phone page, photos, baseline, CSV export |
| `page.html` | Phone page that sends location and shows live values |
| `selftest.py` | Hardware checks |
| `airq.service` | systemd user service, starts at boot (approved by the user; worked on the first drive) |
| `data/airq.db` | SQLite readings and baselines |
| `data/photos/` | Geotagged JPEGs |

- One reading every 2 s and one photo every 10 s. Change with `--interval` and `--photo-every`.
- Raw voltages are always stored. Failed reads are stored as empty with the error text.
- A location older than 15 s is never used. That row and photo are left untagged.
- Each stored photo's EXIF holds GPS (the phone page shows the photo without it), time, and a caption with voltages, `Rs/R0` and any estimate.
- Photos pause when less than 1 GB is free.
- The phone page has no login: anyone on the same Wi-Fi could view it or send a false location. Use only home Wi-Fi or your own hotspot.

### `~/airq-edge` (earlier work, 30 December 2026)

Camera-AI experiments, separate from the gas logger:

- **YOLO26n** on Arm's optimised runtime: general object detector. Logged 931 detections such as keyboards and mice. It has no fire or smoke class.
- **Pyronear YOLO11s**: wildfire-smoke model exported to NCNN at 1024, 640 and 512 pixels, with scripts comparing it to PyTorch. Its only label is `item`, and its accuracy is untested here.
- The scripts expect a USB webcam on `/dev/video0`. They need changing to Picamera2 for the ribbon camera.

It does not run on the drive photos yet.

## 6. Driving

1. Power the Pi. The logger starts by itself. Let the sensor warm up. Longer is better; the datasheet gives no time.
2. Connect the Pi and phone to the same network. In the car, that is the phone's hotspot.
3. Run `./findpi.sh USER KNOWN_HOST` on the laptop to get the Pi's address (the Pi's `.local` name does not work on the phone's hotspot). On the phone open `https://THAT_IP:8443`, accept the certificate warning, press **Start sending location**, and keep the screen on.
4. In open, clean air, log for 5 minutes, then set the baseline (section 7).
5. Drive. Keep the sensor shielded from direct wind and away from the exhaust.

```bash
systemctl --user start airq      # start
systemctl --user stop airq       # stop
journalctl --user -u airq -f     # watch for errors
python3 ~/airquality/drive.py export ~/airquality/data/readings.csv
```

Copy everything to the laptop, from the project folder: `scp -r USER@HOST:airquality/data edge/drive-data/`. Git ignores the copied `data` folder: it holds the track, the photos and the page's private key.

To check a drive, save the export as `backend/data/drives/<date>_raw.csv` and run, from `backend/`, with the Indian times of your trips:

```bash
uv run python -m ml_engine.mobile.drive 2027-01-01 19:24-19:55 19:57-20:15 20:20-20:37
```

It writes `<date>_sections.csv`, which the map shows. That file is the only one git accepts there. Commit it so the team sees the drive, but first check that its first and last
points show nobody's home. The section code only knows the Sion to Chembur road; another route needs its own start point in `drive.py`.
After a calibration has passed, run the command again: sections inside its range then get ug/m3.

## 7. Micrograms and calibration

**The ug/m3 values are rough estimates, not measurements.** They must be labelled that way anywhere they are shown.

Method: **do not use Sion for NO2, its sensor looks stuck**. Note a nearby official station's current ug/m3, take a baseline near it, and scale from there using the datasheet slope.

```
estimate = station value * (Rs / R0)^b       b: CO -1.187, NO2 0.995, NH3 -1.865
```

```bash
python3 ~/airquality/drive.py baseline --co 900 --no2 40     # example numbers, use real ones
```

CO is often published in mg/m3: multiply by 1000. Leave out any gas the station does not report. `export` recalculates estimates from the raw voltages, so better calibration can be applied to old drives.

The datasheet's own ppm formulas are not used directly: with clean air as 1.0 they report about 4.4 ppm CO in clean air.

### What this sensor can and cannot see

| Gas | Datasheet range | Typical Mumbai air | Verdict |
|---|---|---|---|
| CO | 1-1000 ppm | about 0.6-1.4 ppm | Marginal. Traffic plumes plausible |
| NO2 | 0.05-10 ppm | about 0.012-0.056 ppm | Mostly below range. Roadside peaks only |
| NH3 | 1-500 ppm (300 in one table) | usually well under 1 ppm | Use as a relative index only |

The channels also react to other gases, such as alcohol vapour and hydrogen. Temperature, humidity and airflow shift them too.

### Why not the car's PUC test

It measures tailpipe CO in percent, hydrocarbons, or diesel smoke. Limits list no NO2 or NH3. The 0.3% CO limit is 3,000 ppm, about three times this sensor's maximum and thousands of times street level. Exhaust is also hot, wet and full of other gases.

### Route to real values

1. **First:** follow `backend/ml_engine/mobile/calibrate.py`. Ask MPCB, IITM or BMC to place the rig within 10 m of a station for 1-2 weeks, ideally a month. Fit CO and NO2 against `Rs/R0`, temperature and humidity, and test on days left out of the fit.
2. **For dependable numbers:** replace the gas sensor with ppb-class electrochemical CO and NO2 sensors, then do the same comparison.
3. Before either, fit external resistors to **3.3 V, never 5 V**: 47 kOhm for CO and NH3, about 10 kOhm for NO2. Then set the GPIOs to `ip pn`, update the boot line, `RP` and the pull-up checks in the code, and take a new baseline.

Sources: SGX MiCS-6814 datasheet 1143 rev 8; US EPA collocation guide; MPCB Chembur report, March 2024; CSE winter analysis.

## 8. System changes and how to undo them

| Change | Undo |
|---|---|
| I2C enabled in `/boot/firmware/config.txt` | `sudo raspi-config nonint do_i2c 1` |
| `gpio=17,27,22=ip,pu` in the same file | Delete the line and reboot |
| `~/.config/systemd/user/airq.service` | `systemctl --user disable --now airq`, then delete it |

Backup: `/boot/firmware/config.txt.before-gpio` (I2C on, no pull-up line).

## 9. Not done

- Daylight photos. The first drive (1 January 2027, powered by a laptop) worked, but its photos are too dark to use. The car charger did not start the Pi.
- Smoothed (Kalman) columns. Raw data is kept, so these can be added later.
- AI detection on drive photos, and upload to the AirQ Insight backend.
- Out of scope unless asked: flight controller link, drone battery power, 4G.

Flying in Mumbai needs airspace and drone registration rules checked with DGCA first.

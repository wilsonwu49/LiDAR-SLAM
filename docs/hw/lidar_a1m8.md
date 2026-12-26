# RPLIDAR A1M8

First test 2026-12-25, `python tools/test_lidar.py`, 20 s on a laptop.

| Item | Measured |
|---|---|
| Model, firmware, hardware | 24, 1.29, 7 |
| Connection | LiDAR to STC-A0317-R03 adapter (CP2102) to USB |
| Baud rate | 115200 |
| Motor | spins whenever the adapter has USB power |
| Scan mode | standard |
| Scan rate | 6.23 Hz |
| Points per turn | 314 (312 to 317) |
| Repeatability | about 1 to 3 mm within 1 m, 1 to 2 cm at 2 to 3.5 m |
| Framing errors | 0 bytes skipped |

Angles increase clockwise. A distance of 0 means no return.

The script speaks the serial protocol directly with pyserial, so no LiDAR library is used.

## Not measured yet

- Which end of the housing is angle 0
- Faster scan modes and their points per turn
- Startup and running current
- Shortest valid range
- Mounting holes, footprint, scan height, head diameter

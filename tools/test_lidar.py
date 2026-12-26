"""First test of the RPLIDAR A1M8: python tools/test_lidar.py [COM port] [seconds]"""

import struct
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import serial
from serial.tools import list_ports

CP210X_VID = 0x10C4
BAUD = 115200
OUT = Path(__file__).resolve().parent.parent / "logs"


def find_port():
    ports = list(list_ports.comports())
    print("Serial ports found:")
    for p in ports:
        print(f"  {p.device}  {p.description}")
    match = [p.device for p in ports if p.vid == CP210X_VID]
    if len(match) == 1:
        return match[0]
    if not match:
        sys.exit("No LiDAR adapter found. Check the cable, or give the port: python tools/test_lidar.py COM5")
    sys.exit(f"More than one CP210x device: {match}. Give the port: python tools/test_lidar.py {match[0]}")


def request(ser, cmd, want_type):
    ser.reset_input_buffer()
    ser.write(bytes([0xA5, cmd]))
    head = ser.read(7)
    if len(head) != 7 or head[:2] != b"\xa5\x5a" or head[6] != want_type:
        sys.exit(f"Bad reply to command 0x{cmd:02X}: got {head.hex() or 'nothing'}")
    return struct.unpack("<I", head[2:6])[0] & 0x3FFFFFFF


def parse(buf):
    points, skipped, i = [], 0, 0
    while i + 5 <= len(buf):
        b = buf[i:i + 5]
        start, inverse = b[0] & 1, (b[0] >> 1) & 1
        if start == inverse or not b[1] & 1:
            i += 1
            skipped += 1
            continue
        angle = ((b[1] >> 1) | (b[2] << 7)) / 64.0
        dist = (b[3] | (b[4] << 8)) / 4000.0
        points.append((start, angle, dist, b[0] >> 2))
        i += 5
    return points, skipped, buf[i:]


def record(ser, seconds):
    request(ser, 0x20, 0x81)
    buf, rows, skipped = b"", [], 0
    t0 = time.perf_counter()
    while (now := time.perf_counter() - t0) < seconds:
        buf += ser.read(max(5, ser.in_waiting))
        points, bad, buf = parse(buf)
        skipped += bad
        rows += [(now, *p) for p in points]
    return np.array(rows, dtype=float).reshape(-1, 5), skipped


def report(rows, skipped):
    starts = np.flatnonzero(rows[:, 1] == 1)
    if len(starts) < 3:
        sys.exit(f"Only {len(starts)} turns seen in {len(rows)} points. Is the head spinning?")
    turns = len(starts) - 1
    rate = turns / (rows[starts[-1], 0] - rows[starts[0], 0])
    per_turn = np.diff(starts)
    d = rows[:, 3]
    good = d > 0
    print(f"\nTurns:            {turns}")
    print(f"Scan rate:        {rate:.2f} Hz")
    print(f"Points per turn:  {np.median(per_turn):.0f} (from {per_turn.min()} to {per_turn.max()})")
    print(f"Valid points:     {100 * good.mean():.0f}%")
    if good.any():
        print(f"Distances:        {d[good].min():.2f} to {d[good].max():.2f} m")
    print(f"Bytes skipped:    {skipped}")
    return starts


def plot(rows, starts):
    last = rows[starts[-min(6, len(starts))]:starts[-1]]
    last = last[last[:, 3] > 0]
    a, d = np.radians(last[:, 2]), last[:, 3]
    plt.figure(figsize=(8, 8))
    plt.scatter(d * np.sin(a), d * np.cos(a), s=4)
    plt.plot(0, 0, "r^", markersize=10, label="LiDAR (angle 0 is up)")
    plt.axis("equal")
    plt.grid(alpha=0.3)
    plt.xlabel("m")
    plt.ylabel("m")
    plt.legend()
    plt.savefig(OUT / "lidar_scan.png", dpi=130)
    print("\nSaved lidar_scan.png and lidar_scan.npy in logs/")
    plt.show()


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else find_port()
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    ser = serial.Serial(baudrate=BAUD, timeout=1)
    ser.port = port
    ser.dtr = False
    ser.open()
    try:
        ser.write(b"\xa5\x25")
        time.sleep(0.1)
        info = ser.read(request(ser, 0x50, 0x04))
        if len(info) != 20:
            sys.exit("Device info came back incomplete")
        print(f"\nPort:      {port}")
        print(f"Model:     {info[0]}")
        print(f"Firmware:  {info[2]}.{info[1]:02d}")
        print(f"Hardware:  {info[3]}")
        print(f"Serial:    {info[4:].hex().upper()}")
        health = ser.read(request(ser, 0x52, 0x06))
        if len(health) != 3:
            sys.exit("Health reply came back incomplete")
        print(f"Health:    {['good', 'warning', 'ERROR'][min(health[0], 2)]}")
        if health[0] >= 2:
            sys.exit(f"LiDAR reports error code {health[1] | health[2] << 8}. Unplug it and try again.")
        print(f"\nSpinning up, then scanning for {seconds:.0f} s...")
        time.sleep(2)
        rows, skipped = record(ser, seconds)
    finally:
        ser.write(b"\xa5\x25")
        time.sleep(0.1)
        ser.dtr = True
        ser.close()
    starts = report(rows, skipped)
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "lidar_scan.npy", rows)
    plot(rows, starts)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import socket
import struct
import numpy as np
from datetime import datetime

# ============================================================
# CONFIG
# ============================================================

TCP_IP = "192.168.1.103"
TCP_PORT = 4445

SYNC_WORD = 0x11223344
HEADER_SIZE_V4 = 112

# Safety limits (prevent MemoryError)
MAX_CHANNELS = 20000
MAX_SAMPLES = 4096
MAX_PAYLOAD = 500_000_000  # 500MB hard cap

# ============================================================
# Helper
# ============================================================

def recv_exact(sock, size):
    buf = bytearray(size)
    view = memoryview(buf)
    rec = 0
    while rec < size:
        n = sock.recv_into(view[rec:], size - rec)
        if n == 0:
            raise ConnectionError("Socket closed")
        rec += n
    return buf


def find_sync(sock):
    """
    Scan stream until sync word found.
    Prevents header misalignment.
    """
    buffer = bytearray(4)

    while True:
        b = sock.recv(1)
        if not b:
            raise ConnectionError("Socket closed during sync")

        buffer = buffer[1:] + b

        if struct.unpack("<I", buffer)[0] == SYNC_WORD:
            return buffer


# ============================================================
# Decode Header
# ============================================================

def decode_v4_header(header):

    header_size = struct.unpack("<I", header[4:8])[0]
    version     = struct.unpack("<I", header[8:12])[0]
    ts_type     = header[12:16].decode(errors='ignore').strip('\x00')

    sample_count = struct.unpack("<Q", header[16:24])[0]
    timestamp_ns = struct.unpack("<Q", header[24:32])[0]

    num_channels = struct.unpack("<I", header[32:36])[0]
    num_samples  = struct.unpack("<I", header[36:40])[0]
    scale        = struct.unpack("<f", header[64:68])[0]

    timestamp = datetime.fromtimestamp(timestamp_ns / 1e9)

    return {
        "header_size": header_size,
        "version": version,
        "type": ts_type,
        "channels": num_channels,
        "samples": num_samples,
        "scale": scale,
        "timestamp": timestamp
    }


# ============================================================
# TS04 Decode (vectorized, FAST)
# ============================================================

def decode_ts04(payload, num_channels, num_samples, scale):

    data = np.zeros((num_channels, num_samples), dtype=np.float32)
    offset = 0

    for ch in range(num_channels):

        first = struct.unpack("<f", payload[offset:offset+4])[0]
        offset += 4

        diffs = np.frombuffer(
            payload[offset:offset + 2*(num_samples-1)],
            dtype="<i2"
        )
        offset += 2*(num_samples-1)

        # Vectorized cumulative sum
        cumsum = np.cumsum(diffs / scale, dtype=np.float32)
        data[ch, 0] = first
        data[ch, 1:] = first + cumsum

    return data


# ============================================================
# MAIN LOOP
# ============================================================

def run():

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((TCP_IP, TCP_PORT))
    print(f"Connected to {TCP_IP}:{TCP_PORT}")

    try:
        while True:

            # 1️⃣ Resync
            sync = find_sync(sock)

            # 2️⃣ Read rest of header
            rest = recv_exact(sock, HEADER_SIZE_V4 - 4)
            header = sync + rest

            meta = decode_v4_header(header)

            # 3️⃣ Validate header
            if meta["header_size"] != 112:
                print("Invalid header size. Resyncing...")
                continue

            if meta["version"] != 4:
                print("Invalid version. Resyncing...")
                continue

            if meta["type"] not in ("TS02", "TS03", "TS04"):
                print("Invalid type:", meta["type"], "Resyncing...")
                continue

            if meta["channels"] <= 0 or meta["channels"] > MAX_CHANNELS:
                print("Invalid channel count. Resyncing...")
                continue

            if meta["samples"] <= 0 or meta["samples"] > MAX_SAMPLES:
                print("Invalid sample count. Resyncing...")
                continue

            print("\n--- V4 Packet ---")
            print("Type:", meta["type"])
            print("Time:", meta["timestamp"])
            print("Channels:", meta["channels"])
            print("Samples:", meta["samples"])
            print("Scale:", meta["scale"])

            # 4️⃣ Compute payload size safely
            if meta["type"] == "TS04":
                payload_size = meta["channels"] * (
                    4 + 2*(meta["samples"] - 1)
                )
            else:
                payload_size = meta["channels"] * meta["samples"] * 2

            if payload_size <= 0 or payload_size > MAX_PAYLOAD:
                print("Payload size invalid. Resyncing...")
                continue

            payload = recv_exact(sock, payload_size)

            # 5️⃣ Decode (TS04 shown here)
            if meta["type"] == "TS04":
                data = decode_ts04(
                    payload,
                    meta["channels"],
                    meta["samples"],
                    meta["scale"]
                )
            else:
                print("TS02/TS03 not enabled in this build.")
                continue

            print("First channel first 10 samples:")
            print(data[0, :10])

    finally:
        sock.close()


if __name__ == "__main__":
    run()

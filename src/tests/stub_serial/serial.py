"""Stand-in for pyserial, used only by tests/test_daemon.py: a WitMotion sensor lying still with a small
negative tilt (AngleX -1.5 deg, 1 g on Z) and a GPS fix in Evansville. It answers every Modbus read."""
import struct


class SerialException(Exception):
    pass


def _crc(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return struct.pack('<H', crc)


def _gps_words(nmea):
    v = int(round(nmea * 100000)) & 0xFFFFFFFF
    return v & 0xFFFF, v >> 16


class Serial:
    def __init__(self, port, baudrate=9600, timeout=None):
        self.resp = b""

    def reset_input_buffer(self):
        self.resp = b""

    def close(self):
        pass

    def write(self, req):
        addr, func, start, count = struct.unpack(">BBHH", req[:6])
        regs = {r: 0 for r in range(0x34, 0x4D)}
        regs[0x36] = 2048                  # accel z = 1 g
        regs[0x3D] = 65263                 # AngleX raw word for -1.5 deg (two's complement)
        regs[0x4B], regs[0x4C] = _gps_words(3758.2720)    # 37.9712 N
        regs[0x49], regs[0x4A] = _gps_words(-8708.1476)   # -87.1358 W
        body = struct.pack(f">{count}H", *[regs[start + i] for i in range(count)])
        frame = struct.pack(">BBB", addr, 3, count * 2) + body
        self.resp = frame + _crc(frame)

    def read(self, n):
        r, self.resp = self.resp[:n], b""
        return r

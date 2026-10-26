import serial
import time
import struct

def calculate_crc(data):
    crc = 0xFFFF
    for pos in data:
        crc ^= pos
        for _ in range(8):
            if (crc & 1) != 0:
                crc >>= 1
                crc ^= 0xA001
            else:
                crc >>= 1
    return struct.pack('<H', crc)

def read_registers(ser, address, start_reg, count):
    # Construct Modbus RTU Read Holding Registers (0x03) request
    req = struct.pack('>BBHH', address, 0x03, start_reg, count)
    req += calculate_crc(req)
    
    ser.write(req)
    
    # Calculate expected response length: 
    # Address(1) + Function(1) + ByteCount(1) + Data(count*2) + CRC(2)
    expected_len = 5 + (count * 2)
    
    resp = ser.read(expected_len)
    if len(resp) == expected_len and calculate_crc(resp[:-2]) == resp[-2:]:
        return resp[3:-2] # Return just the data bytes
    return None

def main():
    port = "/dev/ttyUSB0"
    baud = 9600
    address = 0x50 # From your screenshot!
    
    print(f"Connecting to {port} at {baud} baud...")
    try:
        ser = serial.Serial(port, baud, timeout=1)
    except Exception as e:
        print(f"Failed to open port: {e}")
        return
        
    print("Sending Modbus Poll to Address 0x50...")
    
    # Try reading Angles (Registers 0x3D, 0x3E, 0x3F) - 3 registers
    # In decimal: 61, 62, 63
    while True:
        data = read_registers(ser, address, 0x3D, 3)
        if data:
            raw_x, raw_y, raw_z = struct.unpack('>hhh', data)
            angle_x = raw_x / 32768.0 * 180.0
            print(f"Angle X (Cross Slope): {angle_x:.2f}", end=' | ')
        else:
            print("Angle: No response", end=' | ')
            
        # Try GPS register block 0x2B (43) to 0x2E (46)
        gps_data_1 = read_registers(ser, address, 0x2B, 4)
        if gps_data_1:
            print(f"Reg 0x2B raw: {gps_data_1.hex()}", end=' | ')
        else:
            print("Reg 0x2B: None", end=' | ')
            
        # Try GPS register block 0x4B (75) to 0x4E (78)
        gps_data_2 = read_registers(ser, address, 0x4B, 4)
        if gps_data_2:
            print(f"Reg 0x4B raw: {gps_data_2.hex()}")
        else:
            print("Reg 0x4B: None")
            
        time.sleep(0.5)

if __name__ == "__main__":
    main()

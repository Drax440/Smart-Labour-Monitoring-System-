/*
  mpu6050_stream.ino — streams MPU6050 readings for the Smart Labour Monitoring System.

  Output (9600 baud, ~20 lines/s), one reading per line, raw sensor units:
      ax,ay,az,gx,gy,gz
  Accelerometer at ±2 g (16384 units = 1 g), gyroscope at ±250 °/s — what
  sensor.py expects. No libraries needed — talks to the MPU6050 over I2C directly.

  Wiring (Arduino Uno):
      MPU6050 VCC -> 5V     MPU6050 GND -> GND
      MPU6050 SDA -> A4     MPU6050 SCL -> A5
      AD0 unconnected (address 0x68); AD0 to VCC gives 0x69 — both are tried.

  Lines starting with '#' are status messages; the Python app ignores them.
*/

#include <Wire.h>

const uint8_t MPU_ADDRS[] = {0x68, 0x69};     // AD0 LOW, AD0 HIGH
const unsigned long SAMPLE_INTERVAL_MS = 50;  // 20 Hz: fits comfortably in 9600 baud

// MPU6050 registers
const uint8_t REG_CONFIG       = 0x1A;  // digital low-pass filter
const uint8_t REG_GYRO_CONFIG  = 0x1B;
const uint8_t REG_ACCEL_CONFIG = 0x1C;
const uint8_t REG_ACCEL_XOUT_H = 0x3B;  // accel(6) temp(2) gyro(6)
const uint8_t REG_PWR_MGMT_1   = 0x6B;
const uint8_t REG_WHO_AM_I     = 0x75;

uint8_t mpuAddr = 0;                    // address the sensor answered on

// Returns the Wire status: 0 = OK, 2 = no answer, 3 = data NACK, 5 = timeout.
uint8_t writeReg(uint8_t addr, uint8_t reg, uint8_t value) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission(true);
}

bool readRegs(uint8_t addr, uint8_t reg, uint8_t *buf, uint8_t count) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(addr, count, (uint8_t)true) != count) return false;
  for (uint8_t i = 0; i < count; i++) {
    buf[i] = Wire.read();
  }
  return true;
}

const char *i2cErrorText(uint8_t err) {
  switch (err) {
    case 2:  return "no answer (not connected, not soldered, or SDA/SCL swapped)";
    case 3:  return "data not acknowledged";
    case 5:  return "bus timeout (SDA or SCL shorted or stuck)";
    default: return "other I2C error";
  }
}

void printHex(uint8_t value) {
  Serial.print("0x");
  if (value < 16) Serial.print('0');
  Serial.print(value, HEX);
}

// Find the sensor on 0x68 or 0x69, wake it and configure it. Prints why if not found.
bool mpuInit() {
  for (uint8_t i = 0; i < sizeof(MPU_ADDRS); i++) {
    uint8_t addr = MPU_ADDRS[i];
    uint8_t err = writeReg(addr, REG_PWR_MGMT_1, 0x00);   // clear sleep bit
    if (err != 0) {
      Serial.print("# ");
      printHex(addr);
      Serial.print(": error ");
      Serial.print(err);
      Serial.print(" - ");
      Serial.println(i2cErrorText(err));
      continue;
    }

    mpuAddr = addr;
    writeReg(addr, REG_ACCEL_CONFIG, 0x00);  // ±2 g  -> 16384 units per g
    writeReg(addr, REG_GYRO_CONFIG, 0x00);   // ±250 °/s
    writeReg(addr, REG_CONFIG, 0x04);        // low-pass filter ~21 Hz (smooths 20 Hz sampling)

    uint8_t who = 0;
    readRegs(addr, REG_WHO_AM_I, &who, 1);
    Serial.print("# MPU6050 ready at ");
    printHex(addr);
    Serial.print(", WHO_AM_I=");
    printHex(who);
    if (who == 0x68)      Serial.println(" (MPU6050)");
    else if (who == 0x70) Serial.println(" (MPU6500 - compatible)");
    else if (who == 0x71) Serial.println(" (MPU9250 - compatible)");
    else                  Serial.println(" (unexpected chip ID)");
    return true;
  }
  return false;
}

void setup() {
  Serial.begin(9600);
  Wire.begin();
  Wire.setWireTimeout(3000, true);          // don't hang forever on a loose wire

  while (!mpuInit()) {
    Serial.println("# MPU6050 not found - check wiring (SDA=A4, SCL=A5, VCC=5V, GND)");
    delay(1000);
  }
}

void loop() {
  static unsigned long last = 0;
  unsigned long now = millis();
  if (now - last < SAMPLE_INTERVAL_MS) return;
  last = now;

  uint8_t buf[14];
  if (!readRegs(mpuAddr, REG_ACCEL_XOUT_H, buf, 14)) {
    Serial.println("# read error - re-initialising MPU6050");
    if (!mpuInit()) delay(1000);
    return;
  }

  // Each value is big-endian: high byte first. Combine the two bytes explicitly.
  int16_t v[7];
  for (uint8_t i = 0; i < 7; i++) {
    v[i] = (int16_t)(((uint16_t)buf[2 * i] << 8) | buf[2 * i + 1]);
  }
  // v[0..2] accel, v[3] temperature (skipped), v[4..6] gyro
  Serial.print(v[0]); Serial.print(',');
  Serial.print(v[1]); Serial.print(',');
  Serial.print(v[2]); Serial.print(',');
  Serial.print(v[4]); Serial.print(',');
  Serial.print(v[5]); Serial.print(',');
  Serial.println(v[6]);
}

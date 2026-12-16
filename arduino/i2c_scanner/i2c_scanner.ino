/*
  i2c_scanner.ino — lists every I2C device the Arduino can see.
  MPU6050 should appear at 0x68 (or 0x69 if AD0 is HIGH).
  Open Serial Monitor at 9600 baud. Rescans every 3 seconds.
*/

#include <Wire.h>

void setup() {
  Serial.begin(9600);
  Wire.begin();
  Wire.setWireTimeout(3000, true);
  Serial.println("I2C scanner started");
}

void loop() {
  int found = 0;
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    uint8_t err = Wire.endTransmission();
    if (err == 0) {
      Serial.print("Device found at 0x");
      if (addr < 16) Serial.print('0');
      Serial.print(addr, HEX);
      if (addr == 0x68 || addr == 0x69) Serial.print("  <-- MPU6050");
      Serial.println();
      found++;
    } else if (err == 4 || err == 5) {
      Serial.print("Bus error/timeout at 0x");
      Serial.println(addr, HEX);
    }
  }
  if (found == 0) {
    Serial.println("No I2C devices found - check soldering and SDA/SCL wiring");
  }
  Serial.println("---");
  delay(3000);
}

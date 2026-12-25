// Lotus AI Studio - Starter ESP32 Firmware (Arduino / Wokwi compatible)
// Protocol: JSON lines over Serial (115200 baud) or easily bridged to MQTT.
// IMPORTANT: Connect a physical hardware E-STOP button inline with actuator power.

#include <Arduino.h>

const int PIN_OPTICAL_SENSOR = 34;
const int PIN_ENCODER_A      = 32;
const int PIN_SERVO_TRAY_A   = 25; // immature (Hạt tươi)
const int PIN_SERVO_TRAY_B   = 26; // mature   (Hạt già)
const int PIN_SERVO_TRAY_C   = 27; // overripe (Hạt đen)
const int PIN_SERVO_RECHECK  = 14; // recheck  (Kiểm tra lại)
const int PIN_ESTOP_IN       = 33; // active LOW

volatile long encoderPulses = 0;
const float PULSES_PER_CM = 12.0;
bool estopActive = false;
unsigned long lastTelemetryMs = 0;

void IRAM_ATTR onEncoderPulse() {
  encoderPulses++;
}

void triggerTray(const String& tray) {
  if (estopActive) return;
  int pin = PIN_SERVO_RECHECK;
  if (tray == "immature") pin = PIN_SERVO_TRAY_A;
  else if (tray == "mature") pin = PIN_SERVO_TRAY_B;
  else if (tray == "overripe") pin = PIN_SERVO_TRAY_C;

  digitalWrite(pin, HIGH);
  delay(80); // Prototype pulse; replace with non-blocking millis() + Servo/PWM
  digitalWrite(pin, LOW);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_OPTICAL_SENSOR, INPUT);
  pinMode(PIN_ENCODER_A, INPUT_PULLUP);
  pinMode(PIN_ESTOP_IN, INPUT_PULLUP);
  pinMode(PIN_SERVO_TRAY_A, OUTPUT);
  pinMode(PIN_SERVO_TRAY_B, OUTPUT);
  pinMode(PIN_SERVO_TRAY_C, OUTPUT);
  pinMode(PIN_SERVO_RECHECK, OUTPUT);
  attachInterrupt(digitalPinToInterrupt(PIN_ENCODER_A), onEncoderPulse, RISING);
}

void loop() {
  bool hwEstop = (digitalRead(PIN_ESTOP_IN) == LOW);
  if (hwEstop) estopActive = true;

  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.indexOf("\"type\": \"estop\"") >= 0 || line.indexOf("\"type\":\"estop\"") >= 0) {
      estopActive = (line.indexOf("true") >= 0) || hwEstop;
    } else if (line.indexOf("\"type\": \"actuate\"") >= 0 || line.indexOf("\"type\":\"actuate\"") >= 0) {
      if (line.indexOf("immature") >= 0) triggerTray("immature");
      else if (line.indexOf("mature") >= 0) triggerTray("mature");
      else if (line.indexOf("overripe") >= 0) triggerTray("overripe");
      else triggerTray("recheck");
    }
  }

  unsigned long now = millis();
  if (now - lastTelemetryMs >= 200) {
    lastTelemetryMs = now;
    float encCm = encoderPulses / PULSES_PER_CM;
    int sensor = digitalRead(PIN_OPTICAL_SENSOR);
    Serial.print("{\"encoder_cm\":");
    Serial.print(encCm, 2);
    Serial.print(",\"sensor\":");
    Serial.print(sensor ? "true" : "false");
    Serial.print(",\"estop\":");
    Serial.print(estopActive ? "true" : "false");
    Serial.println("}");
  }
}

// Lotus AI Studio - Industrial-Ready ESP32 Sorter Firmware (Arduino / PlatformIO)
// Protocol: Non-blocking JSON lines over Serial (115200 baud)
// Features:
//  - Hardware interrupt encoder + live belt speed estimation (cm/s)
//  - Non-blocking multi-channel solenoid/servo pulse control (no delay() stalls)
//  - Physical E-STOP input (active LOW) that immediately cuts all actuator outputs
//  - Host ping/pong heartbeat & command ACK responses
//
// IMPORTANT: Always wire a physical E-STOP switch inline with actuator 12V/24V power.

#include <Arduino.h>

const int PIN_OPTICAL_SENSOR = 34;
const int PIN_ENCODER_A      = 32;
const int PIN_SERVO_TRAY_A   = 25; // immature (Hat tuoi)
const int PIN_SERVO_TRAY_B   = 26; // mature   (Hat gia)
const int PIN_SERVO_TRAY_C   = 27; // overripe (Hat den)
const int PIN_SERVO_RECHECK  = 14; // recheck  (Can kiem tra lai)
const int PIN_ESTOP_IN       = 33; // active LOW (NC physical button to GND)

const float PULSES_PER_CM = 12.0f;
const unsigned long PULSE_DURATION_MS = 85;
const unsigned long TELEMETRY_INTERVAL_MS = 200;

volatile long encoderPulses = 0;
bool softwareEstop = false;
bool estopActive = false;

unsigned long lastTelemetryMs = 0;
long lastTelemetryPulses = 0;

struct ActuatorChannel {
  const char* key;
  int pin;
  bool active;
  unsigned long offAtMs;
};

ActuatorChannel channels[4] = {
  {"immature", PIN_SERVO_TRAY_A, false, 0},
  {"mature",   PIN_SERVO_TRAY_B, false, 0},
  {"overripe", PIN_SERVO_TRAY_C, false, 0},
  {"recheck",  PIN_SERVO_RECHECK, false, 0},
};

String serialBuf = "";

void IRAM_ATTR onEncoderPulse() {
  encoderPulses++;
}

void cutAllActuators() {
  for (int i = 0; i < 4; i++) {
    digitalWrite(channels[i].pin, LOW);
    channels[i].active = false;
    channels[i].offAtMs = 0;
  }
}

void updateActuators(unsigned long nowMs) {
  if (estopActive) {
    cutAllActuators();
    return;
  }
  for (int i = 0; i < 4; i++) {
    if (channels[i].active && (long)(nowMs - channels[i].offAtMs) >= 0) {
      digitalWrite(channels[i].pin, LOW);
      channels[i].active = false;
    }
  }
}

bool triggerTrayNonBlocking(const char* tray, unsigned long nowMs) {
  if (estopActive) return false;
  int idx = 3; // default recheck
  for (int i = 0; i < 4; i++) {
    if (strcmp(channels[i].key, tray) == 0) {
      idx = i;
      break;
    }
  }
  digitalWrite(channels[idx].pin, HIGH);
  channels[idx].active = true;
  channels[idx].offAtMs = nowMs + PULSE_DURATION_MS;
  return true;
}

void handleCommand(const String& line, bool hwEstop, unsigned long nowMs) {
  if (line.indexOf("\"ping\"") >= 0) {
    Serial.print("{\"type\":\"pong\",\"uptime_ms\":");
    Serial.print(nowMs);
    Serial.print(",\"estop\":");
    Serial.print(estopActive ? "true" : "false");
    Serial.println("}");
    return;
  }

  if (line.indexOf("\"reset_encoder\"") >= 0) {
    noInterrupts();
    encoderPulses = 0;
    interrupts();
    lastTelemetryPulses = 0;
    Serial.println("{\"type\":\"ack\",\"cmd\":\"reset_encoder\",\"ok\":true}");
    return;
  }

  if (line.indexOf("\"estop\"") >= 0) {
    softwareEstop = (line.indexOf("true") >= 0);
    estopActive = hwEstop || softwareEstop;
    if (estopActive) cutAllActuators();
    Serial.print("{\"type\":\"ack\",\"cmd\":\"estop\",\"active\":");
    Serial.print(estopActive ? "true" : "false");
    Serial.println("}");
    return;
  }

  if (line.indexOf("\"actuate\"") >= 0) {
    const char* tray = "recheck";
    if (line.indexOf("\"immature\"") >= 0) tray = "immature";
    else if (line.indexOf("\"mature\"") >= 0) tray = "mature";
    else if (line.indexOf("\"overripe\"") >= 0) tray = "overripe";

    bool ok = triggerTrayNonBlocking(tray, nowMs);
    Serial.print("{\"type\":\"ack\",\"cmd\":\"actuate\",\"tray\":\"");
    Serial.print(tray);
    Serial.print("\",\"ok\":");
    Serial.print(ok ? "true" : "false");
    Serial.println("}");
  }
}

void setup() {
  Serial.begin(115200);
  serialBuf.reserve(256);

  pinMode(PIN_OPTICAL_SENSOR, INPUT);
  pinMode(PIN_ENCODER_A, INPUT_PULLUP);
  pinMode(PIN_ESTOP_IN, INPUT_PULLUP);

  for (int i = 0; i < 4; i++) {
    pinMode(channels[i].pin, OUTPUT);
    digitalWrite(channels[i].pin, LOW);
  }
  attachInterrupt(digitalPinToInterrupt(PIN_ENCODER_A), onEncoderPulse, RISING);
}

void loop() {
  unsigned long nowMs = millis();
  bool hwEstop = (digitalRead(PIN_ESTOP_IN) == LOW);
  if (hwEstop) {
    estopActive = true;
    cutAllActuators();
  } else {
    estopActive = softwareEstop;
  }

  updateActuators(nowMs);

  // Non-blocking Serial line reader
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      serialBuf.trim();
      if (serialBuf.length() > 0) {
        handleCommand(serialBuf, hwEstop, nowMs);
      }
      serialBuf = "";
    } else if (c != '\r' && serialBuf.length() < 250) {
      serialBuf += c;
    }
  }

  // Periodic telemetry (5 Hz)
  if (nowMs - lastTelemetryMs >= TELEMETRY_INTERVAL_MS) {
    unsigned long dtMs = nowMs - lastTelemetryMs;
    lastTelemetryMs = nowMs;

    noInterrupts();
    long pulses = encoderPulses;
    interrupts();

    long deltaPulses = pulses - lastTelemetryPulses;
    lastTelemetryPulses = pulses;
    float encCm = pulses / PULSES_PER_CM;
    float speedCms = (dtMs > 0) ? ((deltaPulses / PULSES_PER_CM) / (dtMs / 1000.0f)) : 0.0f;
    int sensor = digitalRead(PIN_OPTICAL_SENSOR);

    Serial.print("{\"encoder_cm\":");
    Serial.print(encCm, 2);
    Serial.print(",\"belt_speed_cms\":");
    Serial.print(speedCms, 2);
    Serial.print(",\"sensor\":");
    Serial.print(sensor ? "true" : "false");
    Serial.print(",\"estop\":");
    Serial.print(estopActive ? "true" : "false");
    Serial.print(",\"hw_estop\":");
    Serial.print(hwEstop ? "true" : "false");
    Serial.println("}");
  }
}

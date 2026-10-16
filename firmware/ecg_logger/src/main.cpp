// ecg_logger 1.0.0: AD8232 + ESP32 -> one CSV line per sample at 360 Hz.
// Line format: t_us,adc,lo_plus,lo_minus   (t_us = esp_timer time since boot, microseconds)
// Lines starting with '#' are comments (header, stats). Send 'h' over serial to get the header again.
// For screening and education only. Not a medical device.
#include <Arduino.h>
#include "esp_timer.h"

#define FW_VERSION   "1.0.0"
#define FS_HZ        360
#define BAUD         921600
#define PIN_ADC      34     // ADC1_CH6, input-only pin (ADC1 only: ADC2 conflicts with WiFi)
#define PIN_LO_PLUS  32
#define PIN_LO_MINUS 33
#define OVERSAMPLE   4
#define QUEUE_LEN    1024

struct Sample {
  int64_t  t_us;
  uint16_t adc;
  uint8_t  lo_plus;
  uint8_t  lo_minus;
};

static QueueHandle_t g_queue;
static volatile uint32_t g_dropped = 0;  // queue full: sample lost
static volatile uint32_t g_late = 0;     // deadline missed by > 1 ms: schedule resynchronised

static void printHeader() {
  Serial.printf("# ecg_logger fw=%s fs=%d baud=%d adc_bits=12 atten=11dB oversample=%d "
                "pins=adc:%d,lo_plus:%d,lo_minus:%d columns=t_us,adc,lo_plus,lo_minus\n",
                FW_VERSION, FS_HZ, BAUD, OVERSAMPLE, PIN_ADC, PIN_LO_PLUS, PIN_LO_MINUS);
}

// Sampler: exact 360 Hz average rate. The period is 2777 + 280/360 us; an integer error
// accumulator adds the extra microsecond when it overflows. Coarse wait with vTaskDelay,
// final stretch by spinning on the microsecond timer.
static void samplerTask(void *) {
  const int64_t BASE_US = 1000000 / FS_HZ;   // 2777
  const int32_t REM_US  = 1000000 % FS_HZ;   // 280
  int32_t err = 0;
  int64_t deadline = esp_timer_get_time() + 100000;  // first sample in 100 ms
  for (;;) {
    int64_t now = esp_timer_get_time();
    while (now < deadline) {
      if (deadline - now > 1800) vTaskDelay(1);
      now = esp_timer_get_time();
    }
    Sample s;
    s.t_us = now;
    uint32_t sum = 0;
    for (int i = 0; i < OVERSAMPLE; i++) sum += analogRead(PIN_ADC);
    s.adc = (uint16_t)((sum + OVERSAMPLE / 2) / OVERSAMPLE);
    s.lo_plus = (uint8_t)digitalRead(PIN_LO_PLUS);
    s.lo_minus = (uint8_t)digitalRead(PIN_LO_MINUS);
    if (xQueueSend(g_queue, &s, 0) != pdTRUE) g_dropped++;

    deadline += BASE_US;
    err += REM_US;
    if (err >= FS_HZ) { err -= FS_HZ; deadline += 1; }
    int64_t t_after = esp_timer_get_time();
    if (t_after > deadline + 1000) {  // overrun: resync instead of bursting
      g_late++;
      deadline = t_after + BASE_US;
      err = 0;
    }
  }
}

void setup() {
  Serial.begin(BAUD);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_ADC, ADC_11db);
  pinMode(PIN_LO_PLUS, INPUT);
  pinMode(PIN_LO_MINUS, INPUT);
  g_queue = xQueueCreate(QUEUE_LEN, sizeof(Sample));
  delay(500);
  printHeader();
  xTaskCreatePinnedToCore(samplerTask, "sampler", 4096, nullptr, 5, nullptr, 0);
}

void loop() {
  static uint32_t last_stat_ms = 0;
  char buf[48];
  Sample s;
  while (Serial.available()) {
    if (Serial.read() == 'h') printHeader();
  }
  if (xQueueReceive(g_queue, &s, pdMS_TO_TICKS(20)) == pdTRUE) {
    int n = snprintf(buf, sizeof(buf), "%lld,%u,%u,%u\n", (long long)s.t_us,
                     (unsigned)s.adc, (unsigned)s.lo_plus, (unsigned)s.lo_minus);
    Serial.write((const uint8_t *)buf, n);
  }
  if (millis() - last_stat_ms >= 10000) {
    last_stat_ms = millis();
    Serial.printf("# stats dropped=%lu late=%lu\n", (unsigned long)g_dropped, (unsigned long)g_late);
  }
}

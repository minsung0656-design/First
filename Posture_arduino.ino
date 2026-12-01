// 자세 교정 알림 - 아두이노 수신 스케치
// PC(pose.py)가 시리얼로 보내는 문자:
//   '0' = 정상(GOOD)       -> 초록 LED (2번 핀)
//   '1' = 불량(BAD)        -> 노랑 LED (4번 핀) + 부저 삑삑
//   '2' = 일시정지(PAUSED) -> 보드 내장 LED (13번)
// ※ 3번 핀의 LED 는 선택 사항입니다 (없어도 됨)
// 5초 동안 신호가 없으면 모두 끔 (PC 프로그램이 멈췄을 때 안전장치)

const int PIN_GOOD   = 2;   // 초록 LED
const int PIN_PAUSED = 3;   // (선택) 일시정지 LED. 없으면 비워 두세요
const int PIN_BAD    = 4;   // 노랑 LED (불량 경고용)
const int PIN_BUZZER = 8;   // 액티브 부저

const unsigned long TIMEOUT_MS = 5000;   // 신호 끊김 판단 시간
const unsigned long BEEP_PERIOD_MS = 1000; // 부저 주기 (1초에 한 번)
const unsigned long BEEP_ON_MS = 150;      // 한 번 울리는 시간

char currentState = 'X';        // 'X' = 대기(신호 없음)
unsigned long lastReceived = 0;

void setup() {
  pinMode(PIN_GOOD, OUTPUT);
  pinMode(PIN_PAUSED, OUTPUT);
  pinMode(PIN_BAD, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(LED_BUILTIN, OUTPUT);  // 보드에 내장된 LED (부품 없이 테스트용)

  Serial.begin(9600);            // pose.py 의 SERIAL_BAUD 와 같아야 함
  allOff();
}

void loop() {
  // 1) 시리얼로 들어온 문자 읽기
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '0' || c == '1' || c == '2') {
      currentState = c;
      lastReceived = millis();
    }
  }

  // 2) 일정 시간 신호가 없으면 대기 상태로
  if (currentState != 'X' && millis() - lastReceived > TIMEOUT_MS) {
    currentState = 'X';
  }

  // 3) 상태에 맞게 출력
  digitalWrite(PIN_GOOD,   currentState == '0' ? HIGH : LOW);
  digitalWrite(PIN_PAUSED, currentState == '2' ? HIGH : LOW);
  digitalWrite(PIN_BAD,    currentState == '1' ? HIGH : LOW);
  digitalWrite(LED_BUILTIN, currentState == '2' ? HIGH : LOW);

  if (currentState == '1' && (millis() % BEEP_PERIOD_MS) < BEEP_ON_MS) {
    digitalWrite(PIN_BUZZER, HIGH);
  } else {
    digitalWrite(PIN_BUZZER, LOW);
  }
}

void allOff() {
  digitalWrite(PIN_GOOD, LOW);
  digitalWrite(PIN_PAUSED, LOW);
  digitalWrite(PIN_BAD, LOW);
  digitalWrite(PIN_BUZZER, LOW);
  digitalWrite(LED_BUILTIN, LOW);
}
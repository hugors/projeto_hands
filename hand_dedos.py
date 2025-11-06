import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Nomes dos dedos e o ponto principal de cada um
dedos = {
    4: "Polegar",
    8: "Indicador",
    12: "Médio",
    16: "Anelar",
    20: "Mínimo"
}

cap = cv2.VideoCapture(0)

with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Loop pelos pontos da mão
                h, w, _ = frame.shape
                for i, landmark in enumerate(hand_landmarks.landmark):
                    if i in dedos:
                        # Converte posição normalizada (0-1) para pixels
                        x, y = int(landmark.x * w), int(landmark.y * h)
                        cv2.putText(frame, dedos[i], (x - 30, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow('MediaPipe Dedos - Teste Hugo', frame)
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()

import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Índices dos pontos principais de cada dedo
DEDO_TIPS = [4, 8, 12, 16, 20]
DEDO_PIPS = [3, 6, 10, 14, 18]  # articulações inferiores

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=1,  # apenas uma mão para simplificar
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:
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

                h, w, _ = frame.shape
                contagem = 0

                # Converter todos os pontos para coordenadas de pixel
                pontos = []
                for lm in hand_landmarks.landmark:
                    pontos.append((int(lm.x * w), int(lm.y * h)))

                # Verifica cada dedo (exceto o polegar, que tem lógica diferente)
                for i in range(1, 5):
                    if pontos[DEDO_TIPS[i]][1] < pontos[DEDO_PIPS[i]][1]:
                        contagem += 1

                # Polegar: compara eixo X (porque ele é lateral)
                if pontos[DEDO_TIPS[0]][0] > pontos[DEDO_PIPS[0]][0]:
                    contagem += 1

                # Mostrar o número de dedos levantados
                cv2.putText(frame, f'Dedos levantados: {contagem}', (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        cv2.imshow('MediaPipe - Contador de Dedos', frame)
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()

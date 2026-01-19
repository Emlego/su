import cv2
import numpy as np
import time

# ==========================
# RASPBERRY PI 3 - USB CAM
# ==========================
CAM_INDEX = 0

# Baja resolución = más FPS
FRAME_W, FRAME_H = 320, 240

# ROI inicial (para 320x240)
INIT_ROI_X = 60
INIT_ROI_Y = 40
INIT_ROI_W = 200
INIT_ROI_H = 160

# Procesamiento ligero
BLUR_K = 5
KERNEL = np.ones((3, 3), np.uint8)

# Umbrales (para baja resolución)
INIT_MOTION_THR = 25
INIT_MOTION_AREA = 600

DETECT_HOLD_SEC = 0.20
SIDE_HOLD_SEC = 0.20

SHOW_MASK = True   # pon False para más FPS
SHOW_ROI = True    # pon False para aún más FPS
USE_MJPG = True    # si tu cámara lo soporta, esto acelera mucho

# ==========================
# TRACKBARS
# ==========================
def nothing(x):
    pass

cv2.namedWindow("Ajustes", cv2.WINDOW_NORMAL)
cv2.createTrackbar("MotionThr", "Ajustes", INIT_MOTION_THR, 255, nothing)
cv2.createTrackbar("MotionArea", "Ajustes", INIT_MOTION_AREA, 20000, nothing)

cv2.createTrackbar("ROI_X", "Ajustes", INIT_ROI_X, FRAME_W - 1, nothing)
cv2.createTrackbar("ROI_Y", "Ajustes", INIT_ROI_Y, FRAME_H - 1, nothing)
cv2.createTrackbar("ROI_W", "Ajustes", INIT_ROI_W, FRAME_W, nothing)
cv2.createTrackbar("ROI_H", "Ajustes", INIT_ROI_H, FRAME_H, nothing)

# ==========================
# CAPTURA (V4L2)
# ==========================
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)

# Intentar MJPG para más rendimiento
if USE_MJPG:
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
cap.set(cv2.CAP_PROP_FPS, 30)

# Reducir buffer para bajar latencia
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("No se pudo abrir la cámara USB. Revisa /dev/video0 o CAM_INDEX.")

prev_gray = None
prev_size = None

last_detect_time = 0
last_side_time = 0
last_side = "CENTRO"

# Para medir FPS
t0 = time.time()
frames = 0
fps = 0.0

print("Presiona 'q' para salir. Ajusta sliders en 'Ajustes'.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("No se pudo leer frame.")
        break

    h, w = frame.shape[:2]

    # ===== FPS (opcional) =====
    frames += 1
    if frames >= 15:
        t1 = time.time()
        fps = frames / (t1 - t0)
        t0 = t1
        frames = 0

    # ===== Leer sliders =====
    motion_thr = cv2.getTrackbarPos("MotionThr", "Ajustes")
    motion_area_min = cv2.getTrackbarPos("MotionArea", "Ajustes")

    roi_x = cv2.getTrackbarPos("ROI_X", "Ajustes")
    roi_y = cv2.getTrackbarPos("ROI_Y", "Ajustes")
    roi_w = cv2.getTrackbarPos("ROI_W", "Ajustes")
    roi_h = cv2.getTrackbarPos("ROI_H", "Ajustes")

    roi_w = max(30, roi_w)
    roi_h = max(30, roi_h)

    roi_x = min(max(0, roi_x), w - 1)
    roi_y = min(max(0, roi_y), h - 1)
    if roi_x + roi_w > w:
        roi_x = w - roi_w
    if roi_y + roi_h > h:
        roi_y = h - roi_h

    x1, y1 = roi_x, roi_y
    x2, y2 = roi_x + roi_w, roi_y + roi_h

    roi = frame[y1:y2, x1:x2]
    roi_hh, roi_ww = roi.shape[:2]

    # ===== Preproceso =====
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (BLUR_K, BLUR_K), 0)

    # FIX: si cambia el tamaño del ROI
    cur_size = (roi_hh, roi_ww)
    if prev_size is None or cur_size != prev_size:
        prev_gray = gray_blur.copy()
        prev_size = cur_size
        cv2.putText(frame, "ROI cambiado: recalibrando...", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if SHOW_ROI:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
        cv2.putText(frame, f"FPS: {fps:.1f}", (5, 235),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("Camara", frame)
        if SHOW_MASK:
            cv2.imshow("Mask Motion", np.zeros_like(gray_blur))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # ===== Movimiento =====
    diff = cv2.absdiff(prev_gray, gray_blur)
    _, mask = cv2.threshold(diff, motion_thr, 255, cv2.THRESH_BINARY)

    # Limpieza rápida
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0
    for c in contours:
        a = cv2.contourArea(c)
        if a > best_area:
            best_area = a
            best = c

    motion_detected = (best is not None and best_area >= motion_area_min)
    prev_gray = gray_blur.copy()

    # Hold detectado
    now = time.time()
    if motion_detected:
        last_detect_time = now
    detected_stable = (now - last_detect_time) <= DETECT_HOLD_SEC

    # ===== Izq / Centro / Der =====
    side = last_side
    left_line = roi_ww // 3
    right_line = 2 * roi_ww // 3

    if detected_stable and best is not None:
        M = cv2.moments(best)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            bx, by, bw, bh = cv2.boundingRect(best)
            cx = bx + bw // 2
            cy = by + bh // 2

        if cx < left_line:
            side = "IZQUIERDA"
        elif cx > right_line:
            side = "DERECHA"
        else:
            side = "CENTRO"

        last_side = side
        last_side_time = now

        # Dibujos ligeros
        cv2.line(roi, (left_line, 0), (left_line, roi_hh), (255, 255, 255), 1)
        cv2.line(roi, (right_line, 0), (right_line, roi_hh), (255, 255, 255), 1)
        cv2.circle(roi, (cx, cy), 3, (255, 255, 255), -1)
        bx, by, bw, bh = cv2.boundingRect(best)
        cv2.rectangle(roi, (bx, by), (bx + bw, by + bh), (255, 255, 255), 1)
    else:
        if (now - last_side_time) > SIDE_HOLD_SEC:
            last_side = "CENTRO"
        side = last_side

    # ===== UI =====
    if SHOW_ROI:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)

    status = "DETECTADO" if detected_stable else "NO"
    cv2.putText(frame, f"Estado: {status}", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Dir: {side}", (5, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (5, 235),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.imshow("Camara", frame)
    if SHOW_MASK:
        cv2.imshow("Mask Motion", mask)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

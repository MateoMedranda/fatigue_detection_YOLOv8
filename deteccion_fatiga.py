# Se importa cv2 para poder utilizar la visión por computadora (procesamiento de imágenes y video)
import cv2
# Se importa os para poder interactuar con el sistema operativo y crear o guardar archivos procesados
import os
# Para manipular archivos facilmente
import shutil
# importamos YOLO desde ultralytics
from ultralytics import YOLO
# Se importa numpy para trabajar con vectores y matrices de gran escala
import numpy as np

from model.driver_monitor import DriverMonitor

print("======================================")
print("\tCargando modelo YOLOv8-Pose")
print("======================================")
model = YOLO('yolov8n-pose.pt')

def listar_camaras(max_cams=5):
    disponibles = []
    for i in range(max_cams):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            disponibles.append(i)
            cap.release()
    return disponibles

camaras = listar_camaras()
print("Cámaras disponibles:", camaras)
cam_index = int(input("Seleccione la cámara: "))
cap = cv2.VideoCapture(cam_index)

if not cap.isOpened():
    print("No se pudo abrir la cámara.")
else:
    print("Cámara abierta con éxito.")

monitor = DriverMonitor()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
out = cv2.VideoWriter('resultado_fatiga.avi', cv2.VideoWriter_fourcc(*'MJPG'), fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    for result in results:
        annotated_frame = result.plot(boxes=False)

        if result.keypoints is not None and len(result.keypoints) > 0:
            kps = result.keypoints.data[0]
            alerts, debug_data = monitor.check_status(kps)

            overlay = annotated_frame.copy()
            cv2.rectangle(overlay, (5, 5), (400, 150), (0, 0, 0), -1)
            annotated_frame = cv2.addWeighted(overlay, 0.6, annotated_frame, 0.4, 0)

            y_debug = 30
            for key, val in debug_data.items():
                cv2.putText(annotated_frame, f"{key}: {val}", (10, y_debug),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_debug += 25

            if alerts:
                y_alert = 200
                for alert in alerts:
                    cv2.putText(annotated_frame, alert, (50, y_alert),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 4)
                    y_alert += 50
            else:
                cv2.putText(annotated_frame, "ESTADO: NORMAL", (50, 200),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    out.write(annotated_frame)
    cv2.imshow("Monitor de Fatiga - Tiempo Real", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("Procesamiento terminado.")

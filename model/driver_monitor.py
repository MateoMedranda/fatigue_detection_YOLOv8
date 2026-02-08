import numpy as np

class DriverMonitor:
    def __init__(self):
        # Constantes que determinarán el umbral de una alerta
        self.EAR_SHOULDER_RATIO_THRESH = 0.4  
        self.HEAD_DROP_THRESH = 30            
        self.HANDS_VISIBLE_CONF = 0.6

        self.nose_y_history = []
        self.max_history_len = 20

    # Calcula la distancia euclidiana entre P1 y P2 cada punto es un arreglo de 2 (X,Y)
    def calculate_distance(self, p1, p2):
        return np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

    def check_status(self, keypoints):
        alerts = []
        debug_data = {} 

        # Transforma los keypoints de tensor en u arreglo de numpy
        kps = keypoints.cpu().numpy()

        # Obtención de los keypoints desde el arreglo de numpy (tomar en cuenta los index necesarios)
        nose = kps[0]
        ear_l, ear_r = kps[3], kps[4]
        shldr_l, shldr_r = kps[5], kps[6]
        wrist_l, wrist_r = kps[9], kps[10]

        # Se calcula la longitud aproximada del cuello calculando la distancia entre el punto medio de las orejas y el punto medio de los hombros (ver anexo 1)
        mid_shldr_y = (shldr_l[1] + shldr_r[1]) / 2
        mid_ear_y = (ear_l[1] + ear_r[1]) / 2
        neck_length = mid_shldr_y - mid_ear_y

        # Se calcula el ancho de los hombros toma las coordenadas X,Y de cada hombro
        shoulder_width = self.calculate_distance(shldr_l[:2], shldr_r[:2])

        ratio = 0

        # Cálculo de un radio de postura para definir si su postura esta colapsada o es normal (ver anexo 2)
        if shoulder_width > 0:
            ratio = neck_length / shoulder_width
            debug_data['Ratio Postura'] = f"{ratio:.2f} (Lim: {self.EAR_SHOULDER_RATIO_THRESH})"

            if ratio < self.EAR_SHOULDER_RATIO_THRESH:
                alerts.append("POSTURA: COLAPSADA")

        # Cálculo del deslizamiento del keypoint de la nariz en el eje Y tomando en cuenta los datos en 20 frames
        current_nose_y = nose[1]
        self.nose_y_history.append(current_nose_y)
        if len(self.nose_y_history) > self.max_history_len:
            self.nose_y_history.pop(0)

        # Si la pose actual es mayor que la pose previa, significa que hubo una caida de cabeza (ver anexo 3)
        drop = 0
        if len(self.nose_y_history) == self.max_history_len:
            avg_prev_y = np.mean(self.nose_y_history[:10])
            avg_curr_y = np.mean(self.nose_y_history[-5:])
            drop = avg_curr_y - avg_prev_y

            debug_data['Caida Cabeza'] = f"{drop:.1f}px (Lim: {self.HEAD_DROP_THRESH})"

            if drop > self.HEAD_DROP_THRESH:
                 alerts.append("ALERTA: CABECEO")

        # Comprobación de confianza del keypoint de las muñecas para comprobar si las manos estan visibles en el volante
        hands_visible = True
        if wrist_l[2] < self.HANDS_VISIBLE_CONF or wrist_r[2] < self.HANDS_VISIBLE_CONF:
            hands_visible = False
            alerts.append("DISTRACCION: MANOS NO VISIBLES")

        debug_data['Manos Visibles'] = str(hands_visible)

        return alerts, debug_data
import cv2
import numpy as np
from ultralytics import YOLO


class TrafikYogunlukAnalizSistemi:
    def __init__(self, model_path, video_path, output_path):
        self.model = YOLO(model_path)
        self.cap = cv2.VideoCapture(video_path)

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30

        self.out = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (self.width, self.height)
        )

        # Trafik analizinde kullanılacak araç sınıfları
        # COCO: car=2, motorcycle=3, bus=5, truck=7
        self.arac_siniflari = [2, 3, 5, 7]

        self.sinif_isimleri = {
            2: "Otomobil",
            3: "Motosiklet",
            5: "Otobus",
            7: "Kamyon"
        }

        # Yol bölgesi ROI
        self.roi = np.array([
            [100, self.height - 50],
            [self.width - 100, self.height - 50],
            [self.width - 300, 150],
            [300, 150]
        ], dtype=np.int32)

    def karar_destek_sistemi(self, arac_sayisi):
        if arac_sayisi <= 10:
            return "DUSUK", 20
        elif arac_sayisi <= 20:
            return "ORTA", 35
        elif arac_sayisi <= 30:
            return "YOGUN", 50
        else:
            return "COK YOGUN", 70

    def roi_icinde_mi(self, cx, cy):
        return cv2.pointPolygonTest(self.roi, (cx, cy), False) >= 0

    def analiz_et(self):
        print("🚦 Trafik yoğunluğu analiz sistemi başlatıldı...")

        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            arac_sayisi = 0
            arac_turleri = {
                "Otomobil": 0,
                "Motosiklet": 0,
                "Otobus": 0,
                "Kamyon": 0
            }

            # ROI çizimi
            cv2.polylines(frame, [self.roi], True, (0, 255, 255), 3)

            # YOLO ile araç tespiti
            results = self.model(
                frame,
                classes=self.arac_siniflari,
                conf=0.35,
                verbose=False
            )

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    if self.roi_icinde_mi(cx, cy):
                        arac_sayisi += 1

                        arac_adi = self.sinif_isimleri.get(cls_id, "Arac")
                        arac_turleri[arac_adi] += 1

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

                        cv2.putText(
                            frame,
                            f"{arac_adi} {conf:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 255),
                            2
                        )

            trafik_durumu, yesil_sure = self.karar_destek_sistemi(arac_sayisi)

            # Bilgi paneli
            cv2.rectangle(frame, (0, 0), (650, 170), (0, 0, 0), -1)

            cv2.putText(
                frame,
                f"ARAC SAYISI: {arac_sayisi}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"TRAFIK DURUMU: {trafik_durumu}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"ONERILEN YESIL ISIK: {yesil_sure} sn",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Oto:{arac_turleri['Otomobil']} Moto:{arac_turleri['Motosiklet']} "
                f"Otobus:{arac_turleri['Otobus']} Kamyon:{arac_turleri['Kamyon']}",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            self.out.write(frame)

        self.cap.release()
        self.out.release()
        print("✅ İşlem tamamlandı! Çıktı videosu oluşturuldu.")


if __name__ == "__main__":
    sistem = TrafikYogunlukAnalizSistemi(
        model_path="yolov8n.pt",
        video_path="trafikvideo.mp4",
        output_path="TRAFIK_ANALIZ_SONUC.mp4"
    )

    sistem.analiz_et()
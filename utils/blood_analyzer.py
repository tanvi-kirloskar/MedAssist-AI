from ultralytics import YOLO


class BloodAnalyzer:

    def __init__(self):

        self.model = YOLO(
            "models/blood_cell/blood_cell_detector.pt"
        )

    def analyze(self, image_path):

        results = self.model.predict(
            image_path,
            conf=0.25
        )

        counts = {
            "RBC": 0,
            "WBC": 0,
            "Platelets": 0
        }

        for r in results:

            classes = r.boxes.cls.tolist()

            for c in classes:

                if int(c) == 0:
                    counts["RBC"] += 1

                elif int(c) == 1:
                    counts["WBC"] += 1

                elif int(c) == 2:
                    counts["Platelets"] += 1

        findings = []

        if counts["WBC"] > 5:
            findings.append(
                "Elevated WBC count observed."
            )

        if counts["Platelets"] < 10:
            findings.append(
                "Low platelet count detected."
            )

        return {
            "counts": counts,
            "findings": findings
        }
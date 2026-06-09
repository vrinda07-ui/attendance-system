import cv2
import os
from deepface import DeepFace
from datetime import datetime


DB_PATH = "dataset"
ATTENDANCE_FILE = "attendance.csv"


def markAttendance(name):
    with open(ATTENDANCE_FILE, "a+") as f:
        f.seek(0)
        data = f.readlines()
        names = [line.split(",")[0] for line in data]

        if name not in names:
            time_now = datetime.now().strftime("%H:%M:%S")
            f.write(f"{name},{time_now}\n")



cap = cv2.VideoCapture(0)

print("Starting camera... Press ENTER to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        
        results = DeepFace.find(
            img_path=frame,
            db_path=DB_PATH,
            enforce_detection=False,
            silent=True
        )

        if len(results) > 0 and not results[0].empty:
            match = results[0].iloc[0]
            identity_path = match["identity"]

            name = os.path.basename(os.path.dirname(identity_path)).upper()

            markAttendance(name)

            cv2.putText(frame, name, (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)

        else:
            cv2.putText(frame, "UNKNOWN", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 0, 255), 2)

    except Exception as e:
        print("Error:", e)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) == 13:
        break

cap.release()
cv2.destroyAllWindows()
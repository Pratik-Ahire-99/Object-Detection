import cv2
import numpy as np
import pyttsx3



# Text-to-Speech 
engine = pyttsx3.init()
engine.setProperty('rate', 130)  # rate or speed of speech 
engine.setProperty('volume', 1.0)  # volume 

# YOLO
net = cv2.dnn.readNet("/home/pratik/Object-Detection/yolo/yolov4.weights", "/home/pratik/Object-Detection/yolo/yolov4.cfg")
with open("/home/pratik/Object-Detection/yolo/coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# webcam initialization
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    # frame is captured from webcam
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Resize frame for YOLO
    height, width, channels = frame.shape
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)

    # Output forwarded
    outs = net.forward(output_layers)

    # Parse outputs
    class_ids = []
    confidences = []
    boxes = []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:  # Accuracy rate
                # Object detected
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # supression for multiple boundry
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    detected_objects = []
    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            detected_objects.append(label)
            confidence = confidences[i]
            color = (0, 255, 0)  # bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Announce detected objects 
    if detected_objects:
        message = "Detected: " + ", ".join(detected_objects)
        print(message)
        engine.say(message)
        engine.runAndWait()

    # Display the frame with detections
    cv2.imshow("Webcam Object Detection", frame)

    # Break the loop by pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

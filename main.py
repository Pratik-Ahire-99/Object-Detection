import cv2
import numpy as np
import os

# Load YOLO pre-trained weights and configuration files
#net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
net = cv2.dnn.readNet("/home/pratik/Object-Detection/yolo/yolov4.weights", "/home/pratik/Object-Detection/yolo/yolov4.cfg")
layer_names = net.getLayerNames()
output_layers = [layer_names[i-1] for i in net.getUnconnectedOutLayers()]

# Load the COCO names (these are the 80 classes YOLO can detect)
with open("/home/pratik/Object-Detection/yolo/coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# Load an image or video
#image = cv2.imread("/home/pratik/Object-Detection/image.jpg")  # Change to the path of your image
# Provide the full path to the image
image_path = "image.jpg"
if not os.path.exists(image_path):
    print(f"Error: File '{image_path}' not found.")
    exit()

image = cv2.imread("/home/pratik/Object-Detection/image.jpg")

if image is None:
    print("Error: Unable to load the image. Check the file path or file integrity.")
    exit()

# Proceed with processing
height, width, channels = image.shape
print(f"Image loaded successfully: {width}x{height}, {channels} channels")

# Resize image for the YOLO model
height, width, channels = image.shape
blob = cv2.dnn.blobFromImage(image, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
net.setInput(blob)


# Run the detection
outs = net.forward(output_layers)

# Parse the output and print detected objects
class_ids = []
confidences = []
boxes = []
for out in outs:
    for detection in out:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]
        if confidence > 0.5:  # Confidence threshold
            center_x = int(detection[0] * width)
            center_y = int(detection[1] * height)
            w = int(detection[2] * width)
            h = int(detection[3] * height)

            # Draw bounding box and label
            cv2.rectangle(image, (center_x - w // 2, center_y - h // 2), 
                          (center_x + w // 2, center_y + h // 2), (0, 255, 0), 2)
            label = str(classes[class_id])
            cv2.putText(image, label, (center_x - w // 2, center_y - h // 2 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            class_ids.append(class_id)
            confidences.append(float(confidence))
            boxes.append([center_x - w // 2, center_y - h // 2, w, h])

# Print detected objects
detected_objects = [classes[class_ids[i]] for i in range(len(class_ids))]
print("Detected objects:", detected_objects)

# Display the output image with bounding boxes and labels
cv2.imshow("Detected Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()


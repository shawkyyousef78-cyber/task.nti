import cv2
import face_recognition
import numpy as np
import json
import os
from datetime import datetime
import threading
import time


class FacialRecognitionSystem:
    def _init_(self, camera_index=1):
        self.camera_index = camera_index
        self.known_face_encodings = []
        self.known_face_names = []
        self.known_face_labels = []  # 'safe' or 'threat'

        # Create face storage directories
        self.faces_dir = 'faces'
        self.safe_dir = os.path.join(self.faces_dir, 'safe')
        self.threat_dir = os.path.join(self.faces_dir, 'threat')

        os.makedirs(self.safe_dir, exist_ok=True)
        os.makedirs(self.threat_dir, exist_ok=True)

        # Load existing face data
        self.load_face_data()

        # Initialize camera
        self.cap = cv2.VideoCapture(camera_index)

        # Optimize camera settings for maximum FPS
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.process_this_frame = True
        self.frame_count = 0
        # Store last valid detection results to prevent flashing
        self.last_face_locations = []
        self.last_face_names = []
        self.last_face_labels = []

        # Colors for different categories
        self.colors = {
            'safe': (0, 255, 0),  # Green
            'threat': (0, 0, 255),  # Red
            'unknown': (0, 255, 255)  # Yellow
        }

        # Capture mode
        self.capture_mode = False
        self.captured_face_encoding = None
        self.captured_face_image = None

        self.window_name = 'Facial Recognition System'
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)

    def load_face_data(self):
        """Load known faces from folder structure"""
        self.known_face_encodings = []
        self.known_face_names = []
        self.known_face_labels = []

        # Load safe faces
        if os.path.exists(self.safe_dir):
            for filename in os.listdir(self.safe_dir):
                if filename.endswith('.json'):
                    json_path = os.path.join(self.safe_dir, filename)
                    try:
                        with open(json_path, 'r') as f:
                            data = json.load(f)
                            encoding = np.array(data['encoding'])
                            name = data['name']

                            self.known_face_encodings.append(encoding)
                            self.known_face_names.append(name)
                            self.known_face_labels.append('safe')
                    except Exception as e:
                        print(f"Error loading safe face {filename}: {e}")

        # Load threat faces
        if os.path.exists(self.threat_dir):
            for filename in os.listdir(self.threat_dir):
                if filename.endswith('.json'):
                    json_path = os.path.join(self.threat_dir, filename)
                    try:
                        with open(json_path, 'r') as f:
                            data = json.load(f)
                            encoding = np.array(data['encoding'])
                            name = data['name']

                            self.known_face_encodings.append(encoding)
                            self.known_face_names.append(name)
                            self.known_face_labels.append('threat')
                    except Exception as e:
                        print(f"Error loading threat face {filename}: {e}")

        print(f"Loaded {len(self.known_face_encodings)} known faces from folders")

    def save_face_data(self, face_encoding, name, label, face_image):
        """Save face data to appropriate folder"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = name.replace(" ", "").replace("/", "").replace("\\", "_")
        base_filename = f"{safe_name}_{timestamp}"

        # Choose directory based on label
        target_dir = self.safe_dir if label == 'safe' else self.threat_dir

        # Save face image
        image_path = os.path.join(target_dir, f"{base_filename}.jpg")
        cv2.imwrite(image_path, face_image)

        # Save face encoding as JSON
        json_path = os.path.join(target_dir, f"{base_filename}.json")
        face_data = {
            'name': name,
            'label': label,
            'encoding': face_encoding.tolist(),
            'timestamp': timestamp,
            'image_file': f"{base_filename}.jpg"
        }

        try:
            with open(json_path, 'w') as f:
                json.dump(face_data, f, indent=2)
            print(f"Saved {name} as {label} in {target_dir}")
            return True
        except Exception as e:
            print(f"Error saving face data: {e}")
            return False

    def add_face(self, face_encoding, name, label, face_image):
        """Add a new face to the database"""
        if self.save_face_data(face_encoding, name, label, face_image):
            self.known_face_encodings.append(face_encoding)
            self.known_face_names.append(name)
            self.known_face_labels.append(label)
            print(f"Added {name} as {label}")

    def recognize_faces(self, frame):
        """Recognize faces in the frame"""
        self.frame_count += 1

        if self.frame_count % 3 == 0:
            # Resize frame for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            # Find face locations and encodings
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            face_names = []
            face_labels = []

            for face_encoding in face_encodings:
                # Compare with known faces
                matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=0.6)
                name = "Unknown"
                label = "unknown"

                # Use the known face with the smallest distance
                face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)

                if len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index] and face_distances[best_match_index] < 0.6:
                        name = self.known_face_names[best_match_index]
                        label = self.known_face_labels[best_match_index]

                face_names.append(name)
                face_labels.append(label)

            if face_locations:
                # Scale back up face locations
                self.last_face_locations = [(top * 4, right * 4, bottom * 4, left * 4) for (top, right, bottom, left) in
                                            face_locations]
                self.last_face_names = face_names
                self.last_face_labels = face_labels
            # If no faces detected, keep showing last valid results for stability

        return self.last_face_locations, self.last_face_names, self.last_face_labels

    def draw_results(self, frame, face_locations, face_names, face_labels):
        """Draw bounding boxes and labels on the frame"""
        display_frame = frame.copy()

        for (top, right, bottom, left), name, label in zip(face_locations, face_names, face_labels):
            # Get color based on label
            color = self.colors.get(label, (255, 255, 255))

            cv2.rectangle(display_frame, (left, top), (right, bottom), color, 3)

            # Draw label background with padding
            label_text = f"{name} ({label.upper()})"
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.6
            thickness = 1

            # Get text size for proper background
            (text_width, text_height), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

            # Draw background rectangle
            cv2.rectangle(display_frame,
                          (left, bottom - text_height - baseline - 10),
                          (left + text_width + 10, bottom),
                          color, cv2.FILLED)

            # Draw text
            cv2.putText(display_frame, label_text, (left + 5, bottom - 5),
                        font, font_scale, (255, 255, 255), thickness)

        return display_frame

    def capture_face_for_labeling(self, frame):
        """Capture a face for manual labeling"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)

        if face_locations:
            # Get the first face found
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
            if face_encodings:
                self.captured_face_encoding = face_encodings[0]
                top, right, bottom, left = face_locations[0]
                self.captured_face_image = frame[top:bottom, left:right].copy()
                print("Face captured! Press 's' for SAFE, 't' for THREAT, or 'c' to cancel")
                return True
        return False

    def run(self):
        """Main loop for facial recognition"""
        print("Facial Recognition System Started")
        print("Controls:")
        print("- Press 'c' to capture a face for labeling")
        print("- Press 's' to mark captured face as SAFE")
        print("- Press 't' to mark captured face as THREAT")
        print("- Press 'q' to quit")
        print("- Press 'r' to reset capture mode")
        print(f"Face data will be saved in: {os.path.abspath(self.faces_dir)}")

        fps_counter = 0
        fps_start_time = time.time()

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            frame = cv2.resize(frame, (640, 480))

            # FPS calculation
            fps_counter += 1
            if fps_counter % 30 == 0:
                fps = 30 / (time.time() - fps_start_time)
                fps_start_time = time.time()
                print(f"FPS: {fps:.1f}")

            if not self.capture_mode:
                # Normal recognition mode
                face_locations, face_names, face_labels = self.recognize_faces(frame)
                display_frame = self.draw_results(frame, face_locations, face_names, face_labels)

                cv2.rectangle(display_frame, (0, 0), (640, 40), (0, 0, 0), cv2.FILLED)
                cv2.putText(display_frame, "Recognition Mode - Press 'c' to capture", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                # Capture mode
                display_frame = frame.copy()

                cv2.rectangle(display_frame, (0, 0), (640, 40), (0, 100, 100), cv2.FILLED)
                cv2.putText(display_frame, "Capture Mode - Position face and press 'c'", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Draw a stable guide rectangle
                height, width = display_frame.shape[:2]
                guide_color = (0, 255, 255)
                cv2.rectangle(display_frame, (width // 4, height // 4), (3 * width // 4, 3 * height // 4), guide_color,
                              3)
                cv2.putText(display_frame, "Position face here", (width // 4 + 10, height // 4 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, guide_color, 2)

            cv2.imshow(self.window_name, display_frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('c'):
                if not self.capture_mode:
                    self.capture_mode = True
                    print("Capture mode activated. Position the face and press 'c' again to capture.")
                else:
                    if self.capture_face_for_labeling(frame):
                        print("Face captured successfully!")
                    else:
                        print("No face detected. Try again.")
            elif key == ord('s') and self.captured_face_encoding is not None:
                name = input("Enter name for this SAFE person: ")
                self.add_face(self.captured_face_encoding, name, 'safe', self.captured_face_image)
                self.captured_face_encoding = None
                self.captured_face_image = None
                self.capture_mode = False
            elif key == ord('t') and self.captured_face_encoding is not None:
                name = input("Enter name for this THREAT person: ")
                self.add_face(self.captured_face_encoding, name, 'threat', self.captured_face_image)
                self.captured_face_encoding = None
                self.captured_face_image = None
                self.capture_mode = False
            elif key == ord('r'):
                self.capture_mode = False
                self.captured_face_encoding = None
                self.captured_face_image = None
                print("Capture mode reset")

        self.cap.release()
        cv2.destroyAllWindows()


if _name_ == "_main_":
    # Initialize and run the facial recognition system
    system = FacialRecognitionSystem(camera_index=1)
    system.run()
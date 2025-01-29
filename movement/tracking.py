import cv2
import numpy as np
import trackpy as tp
import pandas as pd
import matplotlib.pyplot as plt

# Parameters
VIDEO_SOURCE = 0  # Change to 'video.mp4' for a video file or 0 for a webcam
THRESHOLD = 50  # Adjust this for better detection

# Initialize video capture
cap = cv2.VideoCapture(VIDEO_SOURCE)

# Create a list to store detected positions
positions = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale and apply threshold
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, THRESHOLD, 255, cv2.THRESH_BINARY)

    # Detect objects using contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        if cv2.contourArea(contour) > 50:  # Filter out noise
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w // 2, y + h // 2  # Center of object
            positions.append([cx, cy, len(positions)])  # Save (x, y, frame_id)

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Show video with tracking
    cv2.imshow("Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Convert to DataFrame
df = pd.DataFrame(positions, columns=["x", "y", "frame"])

# Use TrackPy to link trajectories
linked_tracks = tp.link(df, search_range=50, memory=5)

# Plot tracking results
plt.figure(figsize=(8, 6))
tp.plot_traj(linked_tracks)
plt.title("Object Tracking with TrackPy")
plt.xlabel("X position")
plt.ylabel("Y position")
plt.show()
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from joblib import load
import os

# -------------------------------------------------
# Load Model
# -------------------------------------------------
try:
    clf = load("data.joblib")
except:
    clf = None
    print("Model file (data.joblib) not found!")

# -------------------------------------------------
# Feature Extraction
# -------------------------------------------------
def checker(img):

    arr = []
    rows, cols = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    arr.append(rows)
    arr.append(cols)
    arr.append(rows / cols)

    _, bwMask = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )

    # Column density
    col_avg = 0
    for col in range(cols):
        black_pixels = np.sum(bwMask[:, col] == 0)
        col_avg += black_pixels / rows
    col_avg /= cols
    arr.append(col_avg)

    # Row transitions
    row_change = 0
    for row in range(rows):
        transitions = np.sum(bwMask[row, :-1] != bwMask[row, 1:])
        row_change += transitions / cols
    row_change /= rows
    arr.append(row_change)

    return [arr]

# -------------------------------------------------
# Prediction
# -------------------------------------------------
def predict_region(features):
    if clf is None:
        return "Other_extended"

    prediction = clf.predict(features)
    return prediction[0]

# -------------------------------------------------
# Classification Function
# -------------------------------------------------
def classify_image(filename):

    img = cv2.imread(filename)
    if img is None:
        messagebox.showerror("Error", "Could not open image.")
        return

    fram = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # SAME preprocessing as training
    linek = np.zeros((11,11),dtype=np.uint8)
    linek[5,...] = 1

    x = cv2.morphologyEx(gray, cv2.MORPH_OPEN, linek, iterations=1)
    gray = gray - x

    kernel = np.ones((3,3), np.uint8)

    _, gray = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    gray = cv2.dilate(gray, kernel, iterations=1)

    # 🔥 IMPORTANT: Use CCOMP again
    contours, hierarchy = cv2.findContours(
        gray, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        area = w * h

        # Remove only very tiny noise
        if area < 200:
            continue

        roi = fram[y:y+h, x:x+w]

        features = checker(roi)
        label = predict_region(features)

        if label == "Printed_extended":
            color = (255, 0, 0)
            text_label = "Printed"

        elif label == "Handwritten_extended":
            color = (0, 255, 0)
            text_label = "Handwritten"

        else:
            color = (0, 0, 255)
            text_label = "Other"

        cv2.rectangle(img, (x, y), (x+w, y+h), color, 1)

    cv2.imwrite("classified_output.png", img)

    messagebox.showinfo("Done", "All text detected.")
    
           
# -------------------------------------------------
# GUI
# -------------------------------------------------
def open_file():
    filename = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.png *.jpg *.jpeg")]
    )
    if filename:
        classify_image(filename)

def save_file():
    if not os.path.exists("classified_output.png"):
        messagebox.showerror("Error", "No classified image found.")
        return

    file_path = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[("PNG File", "*.png")]
    )

    if file_path:
        img = cv2.imread("classified_output.png")
        cv2.imwrite(file_path, img)
        messagebox.showinfo("Saved", "Image saved successfully!")

# -------------------------------------------------
# Main Window
# -------------------------------------------------
root = tk.Tk()
root.title("Prescription Text Classification")
root.geometry("420x320")
root.resizable(False, False)

tk.Label(
    root,
    text="Prescription Text Localization & Classification",
    font=("Arial", 12, "bold")
).pack(pady=20)

tk.Button(
    root,
    text="Choose Prescription Image",
    command=open_file,
    height=2,
    width=30
).pack(pady=10)

tk.Button(
    root,
    text="Save Classified Image",
    command=save_file,
    height=2,
    width=30
).pack(pady=10)

tk.Button(
    root,
    text="Exit",
    command=root.quit,
    height=2,
    width=30
).pack(pady=10)

root.mainloop()
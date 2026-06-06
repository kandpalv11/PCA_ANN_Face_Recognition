import os
import cv2
import numpy as np

def load_faces(dataset_path):

    X = []
    y = []

    label = 0

    for person in os.listdir(dataset_path):

        person_path = os.path.join(dataset_path, person)

        if os.path.isdir(person_path):

            for img_name in os.listdir(person_path):

                img_path = os.path.join(person_path, img_name)

                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    continue

                img = cv2.resize(img, (100,100))

                X.append(img.flatten())
                y.append(label)

            label += 1

    return np.array(X), np.array(y)
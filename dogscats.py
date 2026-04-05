import os
import cv2
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from PIL import Image
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix


dataset_dir = "C:/Internship/Task 3/PetImages"

for folder in ["Cat", "Dog"]:
    folder_path = os.path.join(dataset_dir, folder)
    
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        try:
            img = Image.open(file_path)
            img.verify()
        except:
            os.remove(file_path)

print("Corrupted images removed!")


data = []
labels = []

categories = ["Cat", "Dog"]
path = dataset_dir

for category in categories:
    folder = os.path.join(path, category)
    label = categories.index(category)

    count = 0
    for img_name in os.listdir(folder):
        if count >= 1000:   
            break
        
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue
        
        img = cv2.resize(img, (64, 64))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = img.flatten()

        data.append(img)
        labels.append(label)
        count += 1

data = np.array(data)
labels = np.array(labels)

print("Dataset loaded:", data.shape)


X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

model = SVC(kernel='rbf')
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

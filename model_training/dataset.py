import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

class UTKFaceDataset:
    def __init__(self, data_dir, img_size=(128, 128)):
        self.data_dir = data_dir
        self.img_size = img_size
        self.images = []
        self.ages = []
        self.genders = []
        self.races = []

    def load_data(self, max_samples=None):
        # Reset lists to avoid double loading if called multiple times
        self.images = []
        self.ages = []
        self.genders = []
        self.races = []

        print(f"Loading data from {self.data_dir}...")
        files = os.listdir(self.data_dir)
        
        # Filter for jpg files
        files = [f for f in files if f.endswith('.jpg') or f.endswith('.png')]
        
        if max_samples:
            files = files[:max_samples]

        count = 0
        for file in files:
            try:
                # Parse filename: age_gender_race_date.jpg
                parts = file.split('_')
                if len(parts) < 4:
                    continue
                
                age = int(parts[0])
                gender = int(parts[1]) # 0: Male, 1: Female
                race = int(parts[2])
                
                img_path = os.path.join(self.data_dir, file)
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, self.img_size)
                
                self.images.append(img)
                self.ages.append(age)
                self.genders.append(gender)
                self.races.append(race)
                
                count += 1
                if count % 1000 == 0:
                    print(f"Loaded {count} images...")
                    
            except Exception as e:
                # print(f"Error loading {file}: {e}")
                continue
        
        print(f"Total images loaded: {len(self.images)}")
        
        # Normalize images
        X = np.array(self.images, dtype='float32') / 255.0
        y_age = np.array(self.ages)
        y_gender = np.array(self.genders)
        
        return X, y_age, y_gender

    def get_split_data(self, test_size=0.2, random_state=42):
        X, y_age, y_gender = self.load_data()
        
        # Split data
        X_train, X_test, y_age_train, y_age_test, y_gender_train, y_gender_test = train_test_split(
            X, y_age, y_gender, test_size=test_size, random_state=random_state
        )
        
        return {
            'X_train': X_train, 'X_test': X_test,
            'y_age_train': y_age_train, 'y_age_test': y_age_test,
            'y_gender_train': y_gender_train, 'y_gender_test': y_gender_test
        }

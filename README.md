# Facial Emotion Recognition Using Deep Learning

This project uses a Convolutional Neural Network (CNN) built with TensorFlow/Keras to identify human emotions from facial images or live webcam feeds. It classifies emotions into 7 categories: **Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**.

## 1. Setup

First, install the required Python libraries. Open your terminal in this folder and run:
```bash
pip install -r requirements.txt
```

Download the required Haar Cascade model (used to locate the bounding box of faces before classification):
```bash
python download_haarcascade.py
```

## 2. Dataset Preparation
To train the model yourself, you will need an image dataset like the **FER-2013 dataset**.
1. Download FER-2013 from a source like Kaggle.
2. Structure the dataset in a `data` folder securely inside this directory like this:
```text
Human Facial Emotion Recogning Using Deep Learning/
└── data/
    ├── train/
    │   ├── angry/ (contains .jpg files of angry faces)
    │   ├── disgust/
    │   ├── fear/
    │   ├── happy/
    │   ├── neutral/
    │   ├── sad/
    │   └── surprise/
    └── test/
        ├── angry/
        ├── disgust/
        ├── fear/
        ├── happy/
        ├── neutral/
        ├── sad/
        └── surprise/
```

## 3. Training the Model
Once your `data` repository is in place, run the training script:
```bash
python train.py
```

This will preprocess the dataset, train a 4-block deep Convolutional Neural Network for 50 epochs, and automatically save the resulting model parameters to a file named `emotion_model.h5`.

## 4. Predicting Emotions
Once you have trained the model (or if you manually placed a trained `emotion_model.h5` in the folder), you can test it on a single image file or in a live webcam stream.

**Using Webcam (Live Recognition):**
```bash
python predict.py
```
*(Press 'q' while focused on the video window to quit the camera feed)*

**Using a Local Image File:**
```bash
python predict.py --image "path_to_your_image.jpg"
```

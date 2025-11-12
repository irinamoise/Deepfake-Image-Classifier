# Deepfake-Image-Classifier

🤖 Deepfake Image Classification using Classical Machine Learning Methods
This project aimed to classify deepfake images using classical machine learning methods. Several models (Random Forest, SVM, KNN) were explored, various types of features were extracted from the images, and the impact of preprocessing and hyperparameter tuning on performance was analyzed.

Project by Moise Irina (2nd Year, Group 242, FMI UniBuc).

🎯 Project Goal
The main goal was to classify deepfake images using classical machine learning algorithms, focusing on optimizing performance through efficient preprocessing and hyperparameter tuning.

🛠️ Methods and Models Tested
The Random Forest model provided the highest accuracy on the validation set - 0.82.


1. Image Preprocessing
All images were resized to 128x128 pixels to standardize the input and reduce computational cost.

Other preprocessing techniques included:


Conversion to grayscale: For certain features (LBP, HOG, gradient).


Normalization: Histograms were normalized so that the sum of values was 1.

2. Feature Extraction (Features Engineering)
A combination of features was used to describe the images. The feature extraction function (extract_features) returned a concatenated vector of all this information.



RGB Color Histograms: Histograms with 32 bins were calculated for each channel (R, G, B).


HSV Histogram: The histogram of the H (hue) channel was extracted with 64 bins.


Local Binary Patterns (LBP): LBP was calculated on the grayscale image, and the histogram with 64 bins was extracted.


Gradient (Sobel): The magnitude of the gradient was calculated, and the mean and standard deviation were extracted.


HOG (Histogram of Oriented Gradients): The HOG descriptor was extracted for each image.

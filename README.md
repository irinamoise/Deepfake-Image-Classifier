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

Model,Best Accuracy (Validation),Key Hyperparameters,Observations
Random Forest (RF),0.82 ,n_estimators=300 ,Provided the best results due to its ability to handle a large number of features.
Support Vector Machine (SVM),~0.685 ,"C=10, kernel=′rbf′, gamma=′scale′ ",Performed better on less processed data (only RGB histograms).
K-Nearest Neighbors (KNN),~0.582 ,"Manhattan distance, weights=′distance′ ","Poorer performance, but useful as a baseline model."

📈 Conclusions and Results

Random Forest with combined features (RGB, HSV histograms, LBP, gradient, HOG) yielded the best results, with an accuracy of 0.82 on validation and 0.795 on test.

Random Forest offered the best results because of its capacity to handle a large number of features and avoid overfitting by aggregating the decisions of multiple trees.


SVM results were satisfactory but inferior to Random Forest.


KNN had the weakest performance.

Hyperparameter tuning and careful feature selection were essential for the success of Random Forest on images.

⚠️ Limitations of Classical Methods
Classical machine learning methods have limitations when working with complex images or very large datasets.

Manual feature extraction (features engineering) may not always capture all relevant nuances in the data.

Adding too many features simultaneously for SVM and KNN led to decreased accuracy due to redundancy and noise.

💡 Future Improvements
Data augmentation techniques can be explored to make the models more robust to image variations.

Integrating techniques for automatic feature selection or dimensionality reduction (such as PCA) could increase accuracy and training speed.

Switching to deep learning models (Convolutional Neural Networks) could bring significant improvements, as they can automatically learn complex representations directly from raw data.

Model,Confusion Matrix
Random Forest,
SVM,
KNN,

import pandas as pd #citire fisiere csv
import numpy as np 
import cv2 # pt imagini - citire, redimensionare, clac histogrogr si gradient etc
import os #pathuri catre fisiere
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score #calc acuratete pe validation
from skimage.feature import local_binary_pattern, hog #extragere textura si gradient din imag


#df -> dataframe
#datele se citesc din csv-uri 
#iar prin pd (pandas) se memo intr-un fel de tabele <- dataframes   
datafr_antrenare = pd.read_csv('train.csv')
datafrvalidare = pd.read_csv('validation.csv')


#functie pt calc vct de caracteristici (numerice) ale unei imag
def extract_features(imag_path):
    imag = cv2.imread(imag_path) 
    if imag is None:
        return np.zeros(96 + 64 + 2 + 32)  #return un vect de zerouri 
                                            #96 + 64 + 2 + 32 <- histogr rgb + histogr h + lbp + gradient + hog)
    
    #redimensionare fiindca toate imag tb sa aiba ac. dimens pt a avea vect de lungimi egale
    #128x128 - imag mai mici inseamna mai putine calc la extragerea de features
    imag = cv2.resize(imag, (128, 128))


    
    #histograme RGB -> distributia pixelilor pe canale de culoare 

    #pixel - val intre 0 si 255
    #pixelii se impart in 32 de interv de intensitate pt fiecare canal (rosu, verde, albastru)
    #cu prea putine binuri se pierd detalii, cu prea multe vect devine prea mare
    #flatten pt transf de vectori coloana in vectori simpli
    histogr_r = cv2.calcHist([imag], [0], None, [32], [0, 256]).flatten() 
    histogr_g = cv2.calcHist([imag], [1], None, [32], [0, 256]).flatten()
    histogr_b = cv2.calcHist([imag], [2], None, [32], [0, 256]).flatten()



    # histogr hsv - nuanta, saturatie si luminozitate 

    hsv = cv2.cvtColor(imag, cv2.COLOR_BGR2HSV)
    #openCV foloseste o scala de 0-180 pentru nuanta
    histogr_h = cv2.calcHist([hsv], [0], None, [64], [0, 180]).flatten()
    
    #normalizare histograme pt ca suma lor sa fie 1
    histogr_rgb = np.concatenate([histogr_r, histogr_g, histogr_b]) / (np.sum([histogr_r, histogr_g, histogr_b]) + 1e-6)
    histogr_h = histogr_h / (histogr_h.sum() + 1e-6)
    #1e-6 = val ff mica pt a evita impartirea la 0

    

    #LBP - Local Binary Pattern = extragere textura (modele de granulatie, pete etc)

    gray_scale = cv2.cvtColor(imag, cv2.COLOR_BGR2GRAY) #imaginea in grayscale

    #se calc un pattern binar pt fiecare pixel in functie de vecinii sai
    lbp = local_binary_pattern(gray_scale, P=8, R=1, method='uniform') #P= numar vecini, R=raza de vecini, method= tipul de LBP
    lbp_histogr, _ = np.histogram(lbp, bins=64, range=(0, 64)) #al doilea arg returnat e bin adges, de care nu e nevoie aici
    lbp_histogr = lbp_histogr / (lbp_histogr.sum() + 1e-6)
    


    #gradient - cat de apid se schimba intensitatea de la un pixel la vecinii sai

    #Sobel = derivatele pe orizontala si verticala + filtru kernel 3x3 pt fiecare direcție
    #cv2.CV_64F = tipul de date al imaginii rezultate (valori mari = schimbari bruste de intensit.)
    sobelx = cv2.Sobel(gray_scale, cv2.CV_64F, 1, 0, ksize=3) #detecteaza schimbarile pe orizont.
    sobely = cv2.Sobel(gray_scale, cv2.CV_64F, 0, 1, ksize=3) #... pe verticala

    magnitud_gradient = np.sqrt(sobelx**2 + sobely**2) #magnitudinea gradientului = cat de abrupta e schimbarea de intensitate
                                    
    features_gradient = [magnitud_gradient.mean(), magnitud_gradient.std()]


    
    #HOG (Histogram of Oriented Gradients) - detectie de forme si contururi
    
    #imag impartita in celule de 16x16 pixeli, blocuri de 2x2 celule (pt normalizare)
    #feature_vector=True -> return un vect de caracteristici
    #constr histogr directiilor gradientului pt fiecare celula
    hog_feat = hog(gray_scale, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)

    
    return np.concatenate([histogr_rgb, histogr_h, lbp_histogr, features_gradient, hog_feat]) #vectorul final de caracteristici






# constr vect de caracteristici din imaginile de antrenare si validare 

#setul de antrenare(train)
X_antrenare = []
for imag_id in datafr_antrenare['image_id']:
    path = os.path.join('train', imag_id + '.png')
    X_antrenare.append(extract_features(path))
X_antrenare = np.array(X_antrenare) # transf lista in array numpy
y_antrenare = datafr_antrenare['label'].values #vect de etichete (labels) 


# setul de validare(validation)
X_validare = []
for imag_id in datafrvalidare['image_id']:
    path = os.path.join('validation', imag_id + '.png')
    X_validare.append(extract_features(path))
X_validare = np.array(X_validare)
y_val = datafrvalidare['label'].values




#antrenare Random Forest

# 300 arbori de decizie
#random_state pt reproducibilitate - se vor obtine aceleași rezultate la fiecare rulare
# n_jobs=-1 pt a folosi toate nuclee de procesor disponibile
rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)

# # Selectează doar prima jumătate din datele de train
# half = len(X_antrenare) // 2
# X_antrenare_small = X_antrenare[:half]
# y_antrenare_small = y_antrenare[:half]

rf.fit(X_antrenare, y_antrenare)


#evaluare pe setul de validare
y_pred = rf.predict(X_validare)
print("Acuratete validare RF:", accuracy_score(y_val, y_pred)) #calc procentul de etichete prezise corect

#matricea de confuzie
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_val, y_pred)
print("Matricea de confuzie:\n", cm)

import matplotlib.pyplot as plt
import seaborn as sns

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Matrice de confuzie RF')
plt.show()


#predictii pe setul de test si salvare fisier submission_1

datafr_testare = pd.read_csv('test.csv')
X_testare = []
for imag_id in datafr_testare['image_id']:
    path = os.path.join('test', imag_id + '.png')
    X_testare.append(extract_features(path))
X_testare = np.array(X_testare)

y_testare_predictii = rf.predict(X_testare)

submission = pd.DataFrame({
    'image_id': datafr_testare['image_id'],
    'label': y_testare_predictii
})
submission.to_csv('submission_1.csv', index=False)
print("Fisierul submission_1.csv a fost salvat!")
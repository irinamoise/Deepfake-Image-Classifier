import pandas as pd #citire fisiere csv
import numpy as np 
import cv2 # pt imagini - citire, redimensionare, clac histogrogr si gradient etc
import os #pathuri catre fisiere
from sklearn.metrics import accuracy_score #calc acuratete pe validation
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


#df -> dataframe
#datele se citesc din csv-uri 
#iar prin pd (pandas) se memo intr-un fel de tabele <- dataframes   
datafr_antrenare = pd.read_csv('train.csv')
datafrvalidare = pd.read_csv('validation.csv')


#functie pt calc vct de caracteristici (numerice) ale unei imag
def extract_features(imag_path):
    imag = cv2.imread(imag_path) 
    if imag is None:
        return np.zeros(32*3 + 6)  #return un vect de zerouri 
                                           
    
    #redimensionare fiindca toate imag tb sa aiba ac. dimens pt a avea vect de lungimi egale
    #128x128 - imag mai mici inseamna mai putine calc la extragerea de features
    imag = cv2.resize(imag, (128, 128))

    
    #histograme RGB -> distributia pixelilor pe canale de culoare 

    #pixel - val intre 0 si 255
    #pixelii se impart in 64 de interv de intensitate pt fiecare canal (rosu, verde, albastru)
    #cu prea putine binuri se pierd detalii, cu prea multe vect devine prea mare
    #flatten pt transf de vectori coloana in vectori simpli
    histogr_r = cv2.calcHist([imag], [0], None, [64], [0, 256]).flatten() 
    histogr_g = cv2.calcHist([imag], [1], None, [64], [0, 256]).flatten()
    histogr_b = cv2.calcHist([imag], [2], None, [64], [0, 256]).flatten()

    features = np.concatenate([histogr_r, histogr_g, histogr_b])

    features = features / np.sum(features) #normalizare
    return features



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




# antreneaza KNN cu diferite valori pentru k
for k in [ 5, 11, 12, 13, 14, 15, 17]:
    knn = KNeighborsClassifier(n_neighbors=k, metric='manhattan', weights='distance', n_jobs=-1)
    knn.fit(X_antrenare, y_antrenare)
    y_pred = knn.predict(X_validare)
    print(f"Acuratete KNN cu distanta Manhattan (k={k}):", accuracy_score(y_val, y_pred))


for k in [ 5, 11, 12, 13, 14, 15, 17]:
    knn = KNeighborsClassifier(n_neighbors=k, metric= 'euclidean', weights='distance', n_jobs=-1)
    knn.fit(X_antrenare, y_antrenare)
    y_pred = knn.predict(X_validare)
    print(f"Acuratete KNN cu distanta euclidiana (k={k}):", accuracy_score(y_val, y_pred))


knn = KNeighborsClassifier(n_neighbors=17, metric='manhattan', weights='distance', n_jobs=-1)
knn.fit(X_antrenare, y_antrenare)
y_pred = knn.predict(X_validare)
cm = confusion_matrix(y_val, y_pred)
print("Matricea de confuzie:\n", cm)

import matplotlib.pyplot as plt
import seaborn as sns

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Matrice de confuzie KNN')
plt.show()

#predictii pe setul de test si salvare fisier submission_1

datafr_testare = pd.read_csv('test.csv')
X_testare = []
for imag_id in datafr_testare['image_id']:
    path = os.path.join('test', imag_id + '.png')
    X_testare.append(extract_features(path))
X_testare = np.array(X_testare)

y_testare_predictii = knn.predict(X_testare)

submission = pd.DataFrame({
    'image_id': datafr_testare['image_id'],
    'label': y_testare_predictii
})
submission.to_csv('submission_1.csv', index=False)
print("Fisierul submission_1.csv a fost salvat!")
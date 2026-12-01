
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import  StandardScaler , OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

m = pd.read_csv("TP3-transactions.csv")

print(m.head())
print("Dimensions :", m.shape)
print(m.dtypes)

nb_doublons=m["id_operation"].duplicated().sum()
print("nombre d'operations repetes :",nb_doublons)

m = m.drop_duplicates(subset="id_operation", keep="first")
print("apres suppression :", m.shape)
print("Nombre de lignes restantes :", len(m))

manq=pd.DataFrame({
    "le nombre":m["fraude"].value_counts(),
    "le pourcentage":m["fraude"].value_counts(normalize=True) * 100 })
print(manq)

(m["fraude"].value_counts(normalize=True)*100).plot(kind="bar")
plt.title("Répartition des fraudes")
plt.xlabel("Fraude")
plt.ylabel("pourcentage % ")
plt.show()

cols=["id_operation","id_client","resultat_enquete"]

x=m.drop(columns=cols+["fraude"])
y=m["fraude"]
print("dimension de x :",x.shape)
print("dimension de y :",y.shape)

x_train, x_notfinal, y_train, y_notfinal = train_test_split(x, y,train_size=0.60, random_state=42, stratify=y)
x_val, x_test, y_val, y_test = train_test_split(x_notfinal, y_notfinal,test_size=0.50, random_state=42,stratify=y_notfinal)

print("Train :", x_train.shape)
print("Validation :", x_val.shape)
print("Test :", x_test.shape)

print("Train :", len(x_train) / len(x) * 100, "%")
print("Validation :", len(x_val) / len(x) * 100, "%")
print("Test :", len(x_test) / len(x) * 100, "%")

print("Train --> :")
print(y_train.value_counts(normalize=True) * 100)
print("validation --> ")
print(y_val.value_counts(normalize=True) * 100)
print("test --> ")
print(y_test.value_counts(normalize=True) * 100)

num_cols=x_train.select_dtypes(include=np.number).columns.tolist()
cat_cols=x_train.select_dtypes(include="str").columns.tolist()
print("les variables numeriques --> ",num_cols)
print("les variables categorielles --> ",cat_cols)

num_pipeline=Pipeline([ ("imputer", SimpleImputer(strategy="median")),("scaler",StandardScaler())])
cat_pipeline=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encoder",OneHotEncoder(handle_unknown="ignore"))])
pretraitement=ColumnTransformer([("numerique",num_pipeline,num_cols) , ("categorielle",cat_pipeline,cat_cols)])

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score

dummy = Pipeline([("pretraitement", pretraitement),("classifieur de referance", DummyClassifier(strategy="most_frequent"))])
dummy.fit(x_train, y_train)
y_predict_dummy = dummy.predict(x_val)

dummy_acc = accuracy_score(y_val, y_predict_dummy)
dummy_rec = recall_score(y_val, y_predict_dummy, zero_division=0) 

print("Accuracy :", round(dummy_acc*100,3 ),"% ")
print("Recall :",round( dummy_rec *100,3) ,"%" )


from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import precision_score, f1_score

knn3 = Pipeline([("pretraitement", pretraitement),("classifieur KNN3", KNeighborsClassifier(n_neighbors=3))])
knn11 = Pipeline([("pretraitement", pretraitement),("classifieur KNN11", KNeighborsClassifier(n_neighbors=11))])

knn3.fit(x_train, y_train)
knn11.fit(x_train, y_train)

y_predict_knn3 = knn3.predict(x_val)
y_predict_knn11 = knn11.predict(x_val)

print("KNN:k=3 :")
print("Accuracy :", round(accuracy_score(y_val, y_predict_knn3)*100,3),"%")
print("Precision :",round(precision_score(y_val, y_predict_knn3, zero_division=0)*100,3),"%")
print("Recall :", round(recall_score(y_val, y_predict_knn3, zero_division=0)*100,3),"%")
print("F1 :", round(f1_score(y_val, y_predict_knn3, zero_division=0)*100,3),"%")
print("\nKNN:k=11  :")
print("Accuracy :",round(accuracy_score(y_val, y_predict_knn11)*100,3),"%")
print("Precision :", round(precision_score(y_val, y_predict_knn11, zero_division=0)*100,3),"%")
print("Recall :", round(recall_score(y_val, y_predict_knn11, zero_division=0)*100,3),"%")
print("F1 :", round(f1_score(y_val, y_predict_knn11, zero_division=0)*100,3),"%")
####
from sklearn.metrics import confusion_matrix

print("KNN k=3")
print(confusion_matrix(y_val, y_predict_knn3))

print("\nKNN k=11")
print(confusion_matrix(y_val, y_predict_knn11))


from sklearn.tree import DecisionTreeClassifier
arbre3 = Pipeline([("pretraitement", pretraitement),("classifieur", DecisionTreeClassifier(max_depth=3, random_state=42))])
arbre_full = Pipeline([("pretraitement", pretraitement),("classifieur", DecisionTreeClassifier(max_depth=None, random_state=42))])

arbre3.fit(x_train, y_train)
arbre_full.fit(x_train, y_train)
print("arbre de profondeur 3 :")
print("acurracy train :",round(arbre3.score(x_train,y_train)*100,3),"%")
print("acurracy validation :",round(arbre3.score(x_val,y_val)*100,3),"%")

print("\n arbre de profondeur none :")
print("acurracy train :",round(arbre_full.score(x_train,y_train)*100,3))
print("acurracy validation :",round(arbre_full.score(x_val,y_val)*100,3))

y_pred_arbre3 = arbre3.predict(x_val)
y_pred_arbre_full = arbre_full.predict(x_val)

print("Recall arbre profondeur 3 :", recall_score(y_val, y_pred_arbre3))
print("Recall arbre illimité :", recall_score(y_val, y_pred_arbre_full))

from sklearn.svm import SVC
svm_linear=Pipeline([("pretraitement",pretraitement),("classifieur",SVC(kernel="linear"))]) 
svm_linear.fit(x_train,y_train)
y_pred_svm=svm_linear.predict(x_val)

print("SVM lineaire")
print("Accuracy :", round(accuracy_score(y_val, y_pred_svm)*100,3),"%")
print("Precision :", round(precision_score(y_val, y_pred_svm, zero_division=0)*100,3),"%")
print("Recall :", round(recall_score(y_val, y_pred_svm, zero_division=0)*100,3),"%")
print("F1 :", round(f1_score(y_val, y_pred_svm, zero_division=0)*100,3),"%")


modeles = {
    "Dummy": y_predict_dummy,
    "KNN k=3": y_predict_knn3,
    "KNN k=11": y_predict_knn11,
    "Arbre profondeur 3": y_pred_arbre3,
    "Arbre illimite": y_pred_arbre_full,
    "SVM lineaire": y_pred_svm }
hyperparametres = {
    "Dummy": "strategy='most_frequent'",
    "KNN k=3": "n_neighbors=3",
    "KNN k=11": "n_neighbors=11",
    "Arbre profondeur 3": "max_depth=3",
    "Arbre illimite": "max_depth=None",
    "SVM lineaire": "kernel='linear'" }

resultats = []
for nom, pred in modeles.items():
    resultats.append({
        "Modele": nom,
        "Hyperparametres": hyperparametres[nom],
        "Accuracy %": accuracy_score(y_val, pred)*100,
        "Precision %": precision_score(y_val, pred, zero_division=0)*100,
        "Recall %": recall_score(y_val, pred, zero_division=0)*100,
        "F1 %": f1_score(y_val, pred, zero_division=0)*100 })

tableau = pd.DataFrame(resultats)
print(tableau.round(3))

tableau.set_index("Modele")[["Accuracy %", "Precision %", "Recall %", "F1 %"]].plot(kind="bar",figsize=(12, 6))
plt.title("Comparaison des modeles visuallement")
plt.ylabel("Score (%)")
plt.xlabel("Modele")
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.tight_layout()
plt.show()


y_pred = arbre_full.predict(x_val)
matrice = confusion_matrix(y_val, y_pred)
print(matrice)
vn, fp, fn, vp = matrice.ravel()
print("VN :", vn)
print("FP :", fp)
print("FN :", fn)
print("VP :", vp)

#
probas = arbre_full.predict_proba(x_val)[:, 1]
seuils = [0.3, 0.5, 0.7]
print("arbre_full :")
for seuil in seuils:
    y_pred_seuil = (probas >= seuil).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_val, y_pred_seuil).ravel()

    precision = precision_score(y_val, y_pred_seuil, zero_division=0)
    recall = recall_score(y_val, y_pred_seuil, zero_division=0)

    print("Seuil :", seuil)
    print("FP :", fp, "| FN :", fn)
    print("Precision :", round(precision * 100, 2), "%")
    print("Recall :", round(recall * 100, 2), "%")
    print("####################")

   #
   
probas = arbre3.predict_proba(x_val)[:, 1]
seuils = [0.3, 0.5, 0.7]
print("arbre 3:")
for seuil in seuils:
    y_pred_seuil = (probas >= seuil).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_val, y_pred_seuil).ravel()

    precision = precision_score(y_val, y_pred_seuil, zero_division=0)
    recall = recall_score(y_val, y_pred_seuil, zero_division=0)

    print("Seuil :", seuil)
    print("FP :", fp, "| FN :", fn)
    print("Precision :", round(precision * 100, 2), "%")
    print("Recall :", round(recall * 100, 2), "%")
    print("##################")


kscores = [1, 3, 5, 11, 21]
f1_train = []
f1_val = []
for k in kscores:
    knn = Pipeline([("pretraitement", pretraitement),("classifieur", KNeighborsClassifier(n_neighbors=k)) ])
    knn.fit(x_train, y_train)

    pred_train = knn.predict(x_train)
    pred_val = knn.predict(x_val)

    f1_train.append(f1_score(y_train, pred_train, zero_division=0))
    f1_val.append(f1_score(y_val, pred_val, zero_division=0))
    

plt.plot(kscores, f1_train, marker="o", label="Train")
plt.plot(kscores, f1_val, marker="o", label="Validation")
plt.title("F1-score en fonction de k pour KNN")
plt.xlabel("Valeur de k")
plt.ylabel("F1-score")
plt.xticks(kscores)
plt.legend()
plt.grid()
plt.show()
 
profondeurs = [2, 4, 8, None]
f1_train_arbre = []
f1_val_arbre = []

for profondeur in profondeurs:
    arbre = Pipeline([("pretraitement", pretraitement),("classifieur", DecisionTreeClassifier(max_depth=profondeur, random_state=42))])
    arbre.fit(x_train, y_train)

    pred_train = arbre.predict(x_train)
    pred_val = arbre.predict(x_val)

    f1_train_arbre.append(f1_score(y_train, pred_train, zero_division=0))
    f1_val_arbre.append(f1_score(y_val, pred_val, zero_division=0))
  
table_scores_arbre = pd.DataFrame({
    "Profondeur": profondeurs,
    "F1 Train": np.array(f1_train_arbre),
    "F1 Validation": np.array(f1_val_arbre) })

print(table_scores_arbre.round(3))
labels = ["2", "4", "8", "None"]
plt.plot(labels, f1_train_arbre, marker="o", label="Train")
plt.plot(labels, f1_val_arbre, marker="o", label="Validation")
plt.title("F1-score selon la profondeur de l'arbre")
plt.xlabel("Max depth")
plt.ylabel("F1-score")
plt.legend()
plt.grid()
plt.show()

from sklearn.model_selection import StratifiedKFold, cross_val_score
crossval = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

scores = cross_val_score(knn3,x_train,y_train,cv=crossval,scoring="f1")
print("Scores F1 :", scores.round(3))
print("Moyenne :", scores.mean().round(3))
print("Écart-type :", scores.std().round(3))

from sklearn.model_selection import GridSearchCV
knn = Pipeline([("pretraitement", pretraitement),("classifieur", KNeighborsClassifier())])
parametres = {"classifieur__n_neighbors": [3, 5, 9, 15]}

grid = GridSearchCV(knn,parametres,cv=crossval,scoring="f1")
grid.fit(x_train, y_train)

print("Meilleur k :", grid.best_params_)
print("Meilleur score F1 :", grid.best_score_)

arbre = Pipeline([("pretraitement", pretraitement),("classifieur", DecisionTreeClassifier(random_state=42))])
parametres = {"classifieur__max_depth": [2, 4, 6, 8]}

grid_arbre = GridSearchCV(arbre,parametres,cv=crossval,scoring="f1")
grid_arbre.fit(x_train, y_train)

print("Meilleure profondeur :", grid_arbre.best_params_)
print("Meilleur score F1 :", grid_arbre.best_score_)


x_train_final = pd.concat([x_train, x_val])
y_train_final = pd.concat([y_train, y_val])

meilleur_arbre = grid_arbre.best_estimator_
meilleur_arbre.fit(x_train_final, y_train_final)
y_pred_test = meilleur_arbre.predict(x_test)

from sklearn.base import clone423qwzx
arbre_validation = clone(grid_arbre.best_estimator_)
arbre_validation.fit(x_train, y_train)
y_pred_val_final = arbre_validation.predict(x_val)
 
print("Validation")
print("Accuracy :", round(accuracy_score(y_val, y_pred_val_final)*100, 3), "%")
print("Precision :", round(precision_score(y_val, y_pred_val_final, zero_division=0)*100, 3), "%")
print("Recall :", round(recall_score(y_val, y_pred_val_final, zero_division=0)*100, 3), "%")
print("F1 :", round(f1_score(y_val, y_pred_val_final, zero_division=0)*100, 3), "%")

print("Test ")
print("Accuracy :", round(accuracy_score(y_test, y_pred_test)*100,3),"%")
print("Precision :", round(precision_score(y_test, y_pred_test, zero_division=0)*100,3),"%")
print("Recall :", round(recall_score(y_test, y_pred_test, zero_division=0)*100,3),"%")
print("F1 :", round(f1_score(y_test, y_pred_test, zero_division=0)*100,3),"%")



#
from sklearn.model_selection import GroupShuffleSplit
groups = m["id_client"]

split1 = GroupShuffleSplit(n_splits=1, train_size=0.60, random_state=42)
train_idx, reste_idx = next(split1.split(x, y, groups))
x_train_g = x.iloc[train_idx]
y_train_g = y.iloc[train_idx]
x_reste = x.iloc[reste_idx]
y_reste = y.iloc[reste_idx]
groups_reste = groups.iloc[reste_idx]

split2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=42)
val_idx, test_idx = next(split2.split(x_reste, y_reste, groups_reste))
x_val_group = x_reste.iloc[val_idx]
y_val_group = y_reste.iloc[val_idx]
x_test_group = x_reste.iloc[test_idx]
y_test_group = y_reste.iloc[test_idx]

clients_train = set(groups.iloc[train_idx])
clients_val = set(groups_reste.iloc[val_idx])
clients_test = set(groups_reste.iloc[test_idx])
print("Train / Validation :", len(clients_train & clients_val))
print("Train / Test :", len(clients_train & clients_test))
print("Validation / Test :", len(clients_val & clients_test))

#
svm_balanced = Pipeline([("pretraitement", pretraitement),("classifieur", SVC(kernel="linear", class_weight="balanced"))])
svm_balanced.fit(x_train, y_train)
pred_balanced = svm_balanced.predict(x_val)

tn1, fp1, fn1, tp1 = confusion_matrix(y_val, y_pred_svm).ravel()
tn2, fp2, fn2, tp2 = confusion_matrix(y_val, pred_balanced).ravel()

print("SVM normale")
print("accuracy normal ",round(accuracy_score(y_val, y_pred_svm),2))
print("Recall :", round(recall_score(y_val,  y_pred_svm) * 100, 2), "%")
print("Fausses alertes (FP) :", fp1)

print("\nSVM balanced")
print("accuracy balanced ",round(accuracy_score(y_val,pred_balanced),2))
print("Recall :", round(recall_score(y_val, pred_balanced) * 100, 2), "%")
print("Fausses alertes (FP) :", fp2)





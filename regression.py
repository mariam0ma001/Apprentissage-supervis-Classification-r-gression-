
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

m = pd.read_csv("TP3-logements.csv")
print(m.head())
m.info()

x = m.drop(columns=["id_logement", "prix_dh"])
y = m["prix_dh"]
num_cols=x.select_dtypes(include=np.number).columns.tolist()
cat_cols=x.select_dtypes(include="str").columns.tolist()

print("variables numerques :",num_cols) # type: ignore
print("variables categorielles :",cat_cols)

print(m.isnull().sum())

from sklearn.model_selection import train_test_split
x_train, x_notfinal, y_train, y_notfinal = train_test_split(x, y, train_size=0.60, random_state=42)

x_val, x_test, y_val, y_test = train_test_split(x_notfinal, y_notfinal, test_size=0.50, random_state=42)
print("Train :", x_train.shape)
print("Validation :", x_val.shape)
print("Test :", x_test.shape)

from sklearn.dummy import DummyRegressor
dummy = DummyRegressor(strategy="mean")
dummy.fit(x_train, y_train)
y_predict_dummy = dummy.predict(x_val)


from sklearn.linear_model import LinearRegression
num_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler())])
cat_pipeline = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),("encoder", OneHotEncoder(handle_unknown="ignore"))])
pretraitement = ColumnTransformer([("numerique", num_pipeline, num_cols),("categorielle", cat_pipeline, cat_cols)])

regression_lineaire = Pipeline([("pretraitement", pretraitement),("modele", LinearRegression())])
regression_lineaire.fit(x_train, y_train)
y_predict_linear = regression_lineaire.predict(x_val)

comparaison = pd.DataFrame({ "Prix reel": y_val, "Prix predit": y_predict_linear})
print(comparaison.head())


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
mae = mean_absolute_error(y_val, y_predict_linear)
mse = mean_squared_error(y_val, y_predict_linear)
rmse = np.sqrt(mse)
r2 = r2_score(y_val, y_predict_linear)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE :", rmse)
print("R2 :", r2)


from sklearn.tree import DecisionTreeRegressor
profondeurs = [2, 5, None]
arbres = {}
resultats_arbre = []

for profondeur in profondeurs:
    arbre = Pipeline([("pretraitement", pretraitement),("modele", DecisionTreeRegressor(max_depth=profondeur, random_state=42))])
    arbre.fit(x_train, y_train)

    predict_train = arbre.predict(x_train)
    predict_val = arbre.predict(x_val)

    mae_train = mean_absolute_error(y_train, predict_train)
    mae_val = mean_absolute_error(y_val, predict_val)

    arbres[profondeur] = arbre

    resultats_arbre.append({
        "Profondeur": profondeur,
        "MAE Train": mae_train,
        "MAE Validation": mae_val})

tableau_arbre = pd.DataFrame(resultats_arbre)
print(tableau_arbre.round(2))

comparaison = x_val[["surface_m2", "quartier"]].copy()
comparaison["Prix reel"] = y_val
comparaison["Prix predit"] = y_predict_linear
comparaison["Erreur absolue"] = abs(comparaison["Prix reel"] - comparaison["Prix predit"])

print(comparaison.head(3).round(2))

modeles = {
    "Dummy": dummy,
    "LinearRegression": regression_lineaire,
    "Arbre profondeur 2": arbres[2],
    "Arbre profondeur 5": arbres[5],
    "Arbre illimite": arbres[None] }

resultats = []
for nom, modele in modeles.items():

    pred = modele.predict(x_val)
    resultats.append({
        "Modele": nom,
        "MAE": mean_absolute_error(y_val, pred),
        "RMSE": np.sqrt(mean_squared_error(y_val, pred)),
        "R2": r2_score(y_val, pred) })

tableau_final = pd.DataFrame(resultats)
print(tableau_final.sort_values("MAE").round(2))

x_train_final = pd.concat([x_train, x_val])
y_train_final = pd.concat([y_train, y_val])

best_nom = tableau_final.sort_values("MAE").iloc[0]["Modele"]
print("best modele :", best_nom)
best_modele = modeles[best_nom]

best_modele.fit(x_train_final, y_train_final)
y_predict_test = best_modele.predict(x_test)

mae_test = mean_absolute_error(y_test, y_predict_test)
mse_test = mean_squared_error(y_test, y_predict_test)
rmse_test = np.sqrt(mse_test)
r2_test = r2_score(y_test, y_predict_test)

print("MAE Test :", mae_test)
print("MSE Test :", mse_test)
print("RMSE Test :", rmse_test)
print("R2 Test :", r2_test)

dummy_final = DummyRegressor(strategy="mean")
dummy_final.fit(x_train_final, y_train_final)
y_predict_dummyTest = dummy_final.predict(x_test)

comparaison_test = pd.DataFrame({
    "Modele": ["Dummy ", best_nom],
    "MAE":
       [mean_absolute_error(y_test, y_predict_dummyTest),
        mean_absolute_error(y_test, y_predict_test)],
    "RMSE": 
       [np.sqrt(mean_squared_error(y_test, y_predict_dummyTest)),
        np.sqrt(mean_squared_error(y_test, y_predict_test))],
    "R2":
       [r2_score(y_test, y_predict_dummyTest),
        r2_score(y_test, y_predict_test)]})

print(comparaison_test.round(2))






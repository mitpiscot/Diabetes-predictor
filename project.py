import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve


# -----------------------------
# Generare set de date sintetic
# -----------------------------
np.random.seed(42)
n_samples = 800

data = pd.DataFrame({
	'varsta': np.random.randint(20, 80, n_samples),
	'bmi': np.round(np.random.normal(27, 5, n_samples), 1),
	'tensiune_arteriala': np.round(np.random.normal(80, 12, n_samples), 1),
	'glucoza': np.round(np.random.normal(110, 25, n_samples), 1),
	'insulina': np.round(np.random.normal(90, 30, n_samples), 1),
	'ore_de_somn': np.random.normal(7, 1.5, n_samples).round(1),
	'istoric_in_familie': np.random.choice(['da', 'nu'], n_samples, p=[0.6, 0.4]),
	'sport': np.random.choice(['putin', 'moderat', 'mult'], n_samples, p=[0.5, 0.3, 0.2])
})

# Generare eticheta tinta: diabetic (0 - non diabetic, 1 - diabetic)
data['diabetic'] = (
	(data['glucoza'] > 125) |
	((data['bmi'] > 30) & (data['varsta'] > 45)) |
	((data['istoric_in_familie'] == 'da') & (data['glucoza'] > 110))
).astype(int)

# -----------------------------
# Salvare CSV-uri
# -----------------------------
train, test = train_test_split(data, test_size=0.25, random_state=42)
train.to_csv('train.csv', index=False)
test.to_csv('test.csv', index=False)

# -----------------------------
# Analiza EDA
# -----------------------------

def eda(train_test, name):
	print(f"\n--- EDA: {name} ---")
	print(train_test.info())
	print(train_test.describe())



	# Valori lipsa
	print("Valori lipsa:\n", train_test.isnull().sum())

	# Statistici descriptive
	print("\nStatistici descriptive:\n", train_test.describe(include='all'))

	# Histograme pentru variabile numerice
	numerice = ['varsta', 'bmi', 'tensiune_arteriala', 'glucoza', 'insulina', 'ore_de_somn']
	for col in numerice:
		plt.figure()
		sns.histplot(train_test[col], kde=True)
		plt.title(f'Distributia caracteristicii: {col}')
		plt.xlabel(col)
		plt.ylabel('Frecventa')
		plt.savefig(f'hist_{col}.png')
		plt.close()

	# Countplot pentru non numerice
	for col in ['istoric_in_familie', 'sport']:
		plt.figure()
		sns.countplot(x=col, data=train_test)
		plt.title(f'Countplot pentru {col}')
		plt.ylabel('Frecventa')
		plt.savefig(f'count_{col}.png')
		plt.close()

	# Detectare outlieri IQR
	for col in numerice:
		Q1 = train_test[col].quantile(0.25)
		Q3 = train_test[col].quantile(0.75)
		IQR = Q3 - Q1
		outliers = ((train_test[col] < Q1 - 1.5 * IQR) | (train_test[col] > Q3 + 1.5 * IQR)).sum()
		print(f"{col} are {outliers} outlieri")

	# Boxploturi pentru outlieri
	for col in numerice:
		plt.figure()
		sns.boxplot(x=train_test[col])
		plt.title(f'Boxplot pentru {col}')
		plt.savefig(f'boxplot_{col}.png')
		plt.close()

	# Heatmap corelatii
	plt.figure(figsize=(10, 6))
	sns.heatmap(train_test[numerice].corr(), annot=True, cmap='coolwarm')
	plt.title("Corelatii intre variabilele numerice")
	plt.savefig("matricea_de_corelatii.png")

	# Violin plot intre variabilele numerice si sansa de a fi diabetic
	for col in numerice:
		plt.figure()
		sns.violinplot(x='diabetic', y=col, data=train_test)
		plt.title(f'Relatia {col} vs diabetic')
		plt.savefig(f'violin_{col}.png')

eda(train, 'Train')
eda(test, 'Test')

# -----------------------------
# Modelare si antrenare
# -----------------------------
X_train = pd.get_dummies(train.drop('diabetic', axis=1), drop_first=True)
y_train = train['diabetic']
X_test = pd.get_dummies(test.drop('diabetic', axis=1), drop_first=True)
y_test = test['diabetic']

# Modelul logistic regression din biblioteca scikit-learn
model = LogisticRegression(max_iter=1000, solver='lbfgs', random_state=42)
model.fit(X_train, y_train)
predictii = model.predict(X_test)
probe = model.predict_proba(X_test)[:, 1]

print(f"\n--- Logistic Regression ---")
print(classification_report(y_test, predictii))
print("AUC:", roc_auc_score(y_test, probe))

# Matrice de confuzie
cm = confusion_matrix(y_test, predictii)
sns.heatmap(cm, annot=True, fmt='d')
plt.title(f'Matrice de confuzie - Logistic Regression')
plt.savefig(f'matrice_de_confuzie_Logistic_Regression.png')
plt.clf()

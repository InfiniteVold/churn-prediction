import pandas as pd
import numpy as np
import missingno as msno
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn import metrics
from sklearn.metrics import roc_curve
from sklearn.metrics import recall_score, confusion_matrix, precision_score, f1_score, accuracy_score, classification_report

df = pd.read_csv(r"C:\Users\ADMIN\Desktop\Coding Resources\WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(df.head())
df.shape
df.info()
df.describe() 
msno.matrix(df)
plt.figure(figsize=(10, 6))
msno.bar(df)
plt.figure(figsize=(10, 6))

df = df.drop(columns=['customerID'], axis=1)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.isnull().sum()
df[np.isnan(df['TotalCharges'])]
df.drop(labels=df[df['tenure'] == 0].index, axis=0, inplace = True)
df.fillna(df['TotalCharges'].mean(), inplace=True)
print (df.isnull().sum())

df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1 :'Yes'})
print(df['SeniorCitizen'])
df['InternetService'].describe(include = ['object', 'bool'])

# visualization of categorical features

# donut chart
pio.renderers.default = 'browser' # set the default renderer to browser
g_labels = ['Male', 'Female']
c_labels = ['No', 'Yes']

g_values = [df['gender'].value_counts().get(label, 0) for label in g_labels]
c_values = [df['Churn'].value_counts().get(label, 0) for label in c_labels]

fig = make_subplots(rows=1, cols=2, specs=[[{'type':'domain'}, {'type':'domain'}]])

fig.add_trace(go.Pie(labels=g_labels, values=g_values, name="Gender"), 1, 1)
fig.add_trace(go.Pie(labels=c_labels, values=c_values, name="Churn"), 1, 2)

fig.update_traces(hole=.4, hoverinfo="label+percent+name")

fig.update_layout(
    title_text="Gender and Churn Distributions",
    annotations=[
        dict(text='Gender', x=0.16, y=0.5, font_size=20, showarrow=False),
        dict(text='Churn', x=0.84, y=0.5, font_size=20, showarrow=False)
    ]
)

fig.show() # runs only on jupyter notebook or browser or by maing it a cell using "# %%"

# Data Preprocessing

# def object_to_int(dataframe_series):

def object_to_int_np(dataframe_series):
    le = LabelEncoder()
    dataframe_series = le.fit_transform(dataframe_series)
    return dataframe_series # converts in numpy array format info about index is lost

# code written for my understanding

def object_to_int(dataframe_series):
    if dataframe_series.dtype=='object':
        dataframe_series = LabelEncoder().fit_transform(dataframe_series)
    return dataframe_series
# This function will convert object type columns to integer type if they are of object type, otherwise it will return the series as it is.
# This will be in pandas series format and will retain the index information. Unlike the above example in comment

df = df.apply(lambda x: object_to_int(x) if x.dtype == 'object' else x)
print(df.head())

churn_corr = df.corr()['Churn'].sort_values(ascending=False)

plt.figure(figsize=(14,7))
sns.barplot(x=churn_corr.values, y=churn_corr.index, palette='viridis')
plt.title('Correlation of Features with Churn')
plt.xlabel('Correlation Coefficient')
plt.ylabel('Feature')
plt.show()

x=df.drop(columns = ['Churn'])
y=df['Churn'].values
x_train, x_test, y_train,y_test = train_test_split(x, y, test_size=0.4, random_state=42, stratify=y)
def displot(feature, frame, color='r'):
    plt.figure(figsize=(10, 6))
    plt.title(f'Distribution of {feature}')
    ax = sns.displot(frame[feature], color=color)

num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
for feat in num_cols: displot(feat, df)
df_std = pd.DataFrame(StandardScaler().fit_transform(df[num_cols].astype('float64')), columns=num_cols)
for feat in num_cols: displot(feat, df_std, color='c')
cat_cols_ohe = ['Contract', 'PaymentMethod', 'InternetService'] # one hot encoding
cat_cols_le = list(set(x_train.columns) - set(num_cols) - set(cat_cols_ohe)) # label encoding
scaler = StandardScaler()
x_train[num_cols] = scaler.fit_transform(x_train[num_cols])
x_test[num_cols] = scaler.transform(x_test[num_cols])

# ML model 

# KNN Classifier
knn = KNeighborsClassifier(n_neighbors=11)
knn.fit(x_train, y_train)
y_pred_knn = knn.predict(x_test)
print("KNN Classifier Accuracy:", accuracy_score(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn))

# SVC 
svc_model = SVC(kernel='rbf', C=1.0, probability=True)
svc_model.fit(x_train, y_train)
y_pred_svc = svc_model.predict(x_test)
print("SVC Accuracy:", accuracy_score(y_test, y_pred_svc))
print(classification_report(y_test, y_pred_svc))

# Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=500, oob_score=True, n_jobs=-1, random_state=42)
rf_model.fit(x_train, y_train)
y_pred_rf = rf_model.predict(x_test)
print("Random Forest Classifier Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

plt.figure(figsize=(4,3))
plt.title('Confusion Matrix for Random Forest Classifier')
sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt='d', linecolor='k', linewidths=3)
plt.show()

y_pred_rf_proba = rf_model.predict_proba(x_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_pred_rf_proba)
plt.plot([0,1], [0,1], 'k--')
plt.plot(fpr, tpr, label='Random Forest Classifier', color='r')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for Random Forest Classifier')
plt.show()

# Logistic Regression
lr_model = LogisticRegression()
lr_model.fit(x_train, y_train)
y_pred_lr = lr_model.predict(x_test)
accuracy_lr = accuracy_score(y_test, y_pred_lr)
print("Logistic Regression Accuracy:", accuracy_lr)
print(classification_report(y_test, y_pred_lr))

plt.figure(figsize=(4,3))
sns.heatmap(confusion_matrix(y_test, y_pred_lr),annot=True,fmt = "d",linecolor="k",linewidths=3)
plt.title("LOGISTIC REGRESSION CONFUSION MATRIX",fontsize=14)
plt.show()

y_pred_prob = lr_model.predict_proba(x_test)[:,1]
fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
plt.plot([0, 1], [0, 1], 'k--' )
plt.plot(fpr, tpr, label='Logistic Regression',color = "r")
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Logistic Regression ROC Curve',fontsize=16)
plt.show()

# Decision Tree Classifier
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(x_train, y_train)
y_pred_dt = dt_model.predict(x_test)
print("Decision Tree Classifier Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))

# AdaBoost Classifier
ada_model = AdaBoostClassifier()
ada_model.fit(x_train, y_train)
y_pred_ada = ada_model.predict(x_test)
print("AdaBoost Classifier Accuracy:", accuracy_score(y_test, y_pred_ada))
print(classification_report(y_test, y_pred_ada))

plt.figure(figsize=(4,3))
sns.heatmap(confusion_matrix(y_test, y_pred_ada), annot=True, fmt='d', linecolor='k', linewidths=3)
plt.title("ADABOOST CLASSIFIER CONFUSION MATRIX", fontsize=14)
plt.show()

# Gradient Boosting Classifier
gb_model = GradientBoostingClassifier()
gb_model.fit(x_train, y_train)
y_pred_gb = gb_model.predict(x_test)
print("Gradient Boosting Classifier Accuracy:", accuracy_score(y_test, y_pred_gb))
print(classification_report(y_test, y_pred_gb))

plt.figure(figsize=(4,3))
sns.heatmap(confusion_matrix(y_test, y_pred_gb), annot=True, fmt='d', linecolor='k', linewidths=3)
plt.title("GRADIENT BOOSTING CLASSIFIER CONFUSION MATRIX", fontsize=14)
plt.show()

# Voting Classifier
from sklearn.ensemble import VotingClassifier
voting_model = VotingClassifier(estimators=[
    ('knn', knn),
    ('svc', svc_model),
    ('rf', rf_model),
    ('lr', lr_model),
    ('dt', dt_model),
    ('ada', ada_model),
    ('gb', gb_model)
], voting='soft')
voting_model.fit(x_train, y_train)
y_pred_voting = voting_model.predict(x_test)
print("Voting Classifier Accuracy:", accuracy_score(y_test, y_pred_voting))
print(classification_report(y_test, y_pred_voting))

plt.figure(figsize=(4,3))
sns.heatmap(confusion_matrix(y_test, y_pred_voting), annot=True, fmt='d', linecolor='k', linewidths=3)
plt.title("VOTING CLASSIFIER CONFUSION MATRIX", fontsize=14)
plt.show()

"""
Customer Churn Analysis - Telecom Dataset
Author: Shruti Harsh
"""

# ── 1. IMPORTS ────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

# ── 2. LOAD DATA ──────────────────────────────────────────────────────────────
df = pd.read_csv('telecom_churn.csv')

print("=" * 60)
print("CUSTOMER CHURN ANALYSIS")
print("=" * 60)
print(f"\nDataset shape: {df.shape}")
print(f"Churn rate: {(df['Churn']=='Yes').mean()*100:.1f}%")
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum()>0]}")
print(f"\nData types:\n{df.dtypes.value_counts()}")

# ── 3. EDA ────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Customer Churn - Exploratory Data Analysis', fontsize=14, fontweight='bold')

# Churn distribution
churn_counts = df['Churn'].value_counts()
axes[0,0].pie(churn_counts, labels=churn_counts.index, autopct='%1.1f%%',
              colors=['#2563eb','#ef4444'], startangle=90)
axes[0,0].set_title('Churn Distribution')

# Tenure vs Churn
df.boxplot(column='tenure', by='Churn', ax=axes[0,1], patch_artist=True)
axes[0,1].set_title('Tenure by Churn Status')
axes[0,1].set_xlabel('Churn')
axes[0,1].set_ylabel('Tenure (months)')

# Monthly Charges vs Churn
df.boxplot(column='MonthlyCharges', by='Churn', ax=axes[0,2], patch_artist=True)
axes[0,2].set_title('Monthly Charges by Churn')
axes[0,2].set_xlabel('Churn')
axes[0,2].set_ylabel('Monthly Charges ($)')

# Contract type vs Churn
contract_churn = df.groupby(['Contract', 'Churn']).size().unstack()
contract_churn.plot(kind='bar', ax=axes[1,0], color=['#2563eb','#ef4444'], rot=20)
axes[1,0].set_title('Contract Type vs Churn')
axes[1,0].set_xlabel('')
axes[1,0].legend(title='Churn')

# Internet Service vs Churn
internet_churn = df.groupby(['InternetService', 'Churn']).size().unstack()
internet_churn.plot(kind='bar', ax=axes[1,1], color=['#2563eb','#ef4444'], rot=20)
axes[1,1].set_title('Internet Service vs Churn')
axes[1,1].set_xlabel('')
axes[1,1].legend(title='Churn')

# Payment Method vs Churn
pay_churn = df.groupby(['PaymentMethod', 'Churn']).size().unstack()
pay_churn.plot(kind='bar', ax=axes[1,2], color=['#2563eb','#ef4444'], rot=20)
axes[1,2].set_title('Payment Method vs Churn')
axes[1,2].set_xlabel('')
axes[1,2].legend(title='Churn')

plt.tight_layout()
plt.savefig('eda_charts.png', bbox_inches='tight')
plt.close()
print("\n[Saved] eda_charts.png")

# Key EDA findings
print("\n── KEY EDA FINDINGS ──")
for contract in df['Contract'].unique():
    rate = (df[df['Contract']==contract]['Churn']=='Yes').mean()*100
    print(f"  Churn rate ({contract}): {rate:.1f}%")

print()
for service in df['InternetService'].unique():
    rate = (df[df['InternetService']==service]['Churn']=='Yes').mean()*100
    print(f"  Churn rate ({service}): {rate:.1f}%")

# ── 4. FEATURE ENGINEERING ────────────────────────────────────────────────────
print("\n── FEATURE ENGINEERING ──")

df_model = df.copy()
df_model.drop('customerID', axis=1, inplace=True)

# Encode binary columns
binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService',
               'PaperlessBilling', 'Churn']
for col in binary_cols:
    df_model[col] = (df_model[col].isin(['Yes', 'Female', '1'])).astype(int)
    if col == 'gender':
        df_model[col] = LabelEncoder().fit_transform(df[col])

# One-hot encode multi-category columns
cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
            'Contract', 'PaymentMethod']
df_model = pd.get_dummies(df_model, columns=cat_cols, drop_first=True)

# New features
df_model['ChargesPerMonth'] = df_model['TotalCharges'] / (df_model['tenure'] + 1)
df_model['IsLongTerm'] = (df_model['tenure'] > 36).astype(int)

print(f"  Features after engineering: {df_model.shape[1]-1}")
print(f"  Total records: {df_model.shape[0]}")

# ── 5. MODEL TRAINING ─────────────────────────────────────────────────────────
X = df_model.drop('Churn', axis=1)
y = df_model['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print("\n── MODEL TRAINING ──")
print(f"  Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)
lr_pred = lr.predict(X_test_sc)
lr_prob = lr.predict_proba(X_test_sc)[:,1]
lr_acc  = accuracy_score(y_test, lr_pred)
lr_auc  = roc_auc_score(y_test, lr_prob)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:,1]
rf_acc  = accuracy_score(y_test, rf_pred)
rf_auc  = roc_auc_score(y_test, rf_prob)

print("\n── MODEL RESULTS ──")
print(f"\n  Logistic Regression:")
print(f"    Accuracy : {lr_acc*100:.1f}%")
print(f"    ROC-AUC  : {lr_auc:.3f}")

print(f"\n  Random Forest:")
print(f"    Accuracy : {rf_acc*100:.1f}%")
print(f"    ROC-AUC  : {rf_auc:.3f}")

print(f"\n  Detailed Report — Random Forest:")
print(classification_report(y_test, rf_pred, target_names=['No Churn','Churn']))

# ── 6. VISUALIZATIONS ─────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Model Evaluation', fontsize=14, fontweight='bold')

# ROC Curves
for prob, label, color in [(lr_prob,'Logistic Reg','#2563eb'),(rf_prob,'Random Forest','#16a34a')]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    axes[0].plot(fpr, tpr, label=f'{label} (AUC={auc:.3f})', color=color, lw=2)
axes[0].plot([0,1],[0,1],'--', color='gray')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curve')
axes[0].legend()

# Confusion Matrix - Random Forest
cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt='d', ax=axes[1],
            cmap='Blues', xticklabels=['No Churn','Churn'],
            yticklabels=['No Churn','Churn'])
axes[1].set_title('Confusion Matrix (Random Forest)')
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')

# Feature Importance
feat_imp = pd.Series(rf.feature_importances_, index=X.columns)
top10 = feat_imp.nlargest(10)
top10.plot(kind='barh', ax=axes[2], color='#2563eb')
axes[2].set_title('Top 10 Feature Importances')
axes[2].set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('model_evaluation.png', bbox_inches='tight')
plt.close()
print("\n[Saved] model_evaluation.png")

# ── 7. BUSINESS INSIGHTS ──────────────────────────────────────────────────────
print("\n── BUSINESS INSIGHTS ──")
print("  1. Month-to-month customers churn significantly more than annual/biannual contract holders.")
print("  2. Fiber optic customers show higher churn — likely due to price sensitivity.")
print("  3. Customers using electronic check as payment method churn at higher rates.")
print("  4. Tenure is the strongest retention indicator — customers beyond 36 months rarely churn.")
print("  5. Lack of tech support and online security are key churn drivers.")
print("\n  RECOMMENDATIONS:")
print("  → Target month-to-month customers with contract upgrade incentives.")
print("  → Offer bundled tech support to high-risk segments.")
print("  → Review fiber optic pricing vs competitor benchmarks.")
print("  → Launch loyalty programs for customers in months 12–24 to push past churn-risk window.")

print("\n✓ Analysis complete.")

# ============================================================
#  PROJECT 2: CUSTOMER CHURN ANALYSIS
#  Tools: Python, Pandas, Matplotlib, Scikit-learn
#  Dataset: Telco Customer Churn (download from Kaggle)
#  Author: [Your Name]
# ============================================================

# STEP 1: IMPORT LIBRARIES
# Install with: pip3 install pandas matplotlib scikit-learn --break-system-packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Machine learning tools
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix


# ============================================================
# STEP 2: LOAD THE DATASET
# ============================================================
# Download "Telco Customer Churn" dataset from Kaggle:
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Rename the file to: telco_churn.csv
# Put it in the same folder as this script

df = pd.read_csv('telco_churn.csv')

print("Shape:", df.shape)
print(df.head())
print("\nColumns:", df.columns.tolist())


# ============================================================
# STEP 3: CLEAN THE DATA
# ============================================================

# Check missing values
print("\nMissing values:\n", df.isnull().sum())

# Drop rows with missing values
df.dropna(inplace=True)

# Check churn rate
churn_counts = df['Churn'].value_counts()
churn_rate = (df['Churn'] == 'Yes').mean() * 100
print(f"\nChurn Rate: {churn_rate:.1f}%")
print(churn_counts)


# ============================================================
# STEP 4: ANALYSE THE DATA
# ============================================================

# --- 4a. Churn by Contract Type ---
# Month-to-month customers churn way more than annual contract customers
churn_by_contract = (
    df.groupby('Contract')['Churn']
    .apply(lambda x: (x == 'Yes').mean() * 100)
    .sort_values(ascending=False)
)
print("\nChurn Rate by Contract:")
print(churn_by_contract)

# --- 4b. Churn by Tenure Group ---
# New customers (0-12 months) churn the most
df['TenureGroup'] = pd.cut(
    df['Tenure'],
    bins=[0, 12, 24, 36, 48, 60, 72],
    labels=['0-12m', '13-24m', '25-36m', '37-48m', '49-60m', '61-72m']
)
churn_by_tenure = (
    df.groupby('TenureGroup', observed=True)['Churn']
    .apply(lambda x: (x == 'Yes').mean() * 100)
)
print("\nChurn Rate by Tenure:")
print(churn_by_tenure)

# --- 4c. Churn by Internet Service ---
churn_by_internet = (
    df.groupby('InternetService')['Churn']
    .apply(lambda x: (x == 'Yes').mean() * 100)
)
print("\nChurn Rate by Internet Service:")
print(churn_by_internet)

# --- 4d. Average Monthly Charges ---
avg_charges = df.groupby('Churn')['MonthlyCharges'].mean()
print("\nAvg Monthly Charges by Churn:")
print(avg_charges)


# ============================================================
# STEP 5: BUILD THE MACHINE LEARNING MODEL
# ============================================================

# Convert text columns to numbers (ML only works with numbers)
df_ml = df.copy()
le = LabelEncoder()

cat_cols = [
    'Partner', 'Dependents', 'InternetService',
    'TechSupport', 'Contract', 'PaymentMethod', 'Churn'
]
for col in cat_cols:
    df_ml[col] = le.fit_transform(df_ml[col])

# Remove columns we don't need for prediction
df_ml.drop(['CustomerID', 'TenureGroup'], axis=1, inplace=True, errors='ignore')

# Split into features (X) and target (y)
X = df_ml.drop('Churn', axis=1)   # everything except Churn
y = df_ml['Churn']                 # just the Churn column

# Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")

# Train the Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, y_pred) * 100
cm = confusion_matrix(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy:.1f}%")
print("Confusion Matrix:")
print(cm)


# ============================================================
# STEP 6: VISUALISE — BUILD THE DASHBOARD
# ============================================================

COLORS = {
    'blue':   '#378ADD', 'teal':   '#1D9E75',
    'coral':  '#D85A30', 'purple': '#7F77DD',
    'amber':  '#EF9F27', 'bg':     '#F8F8F8',
    'card':   '#FFFFFF', 'text':   '#2C2C2A', 'muted':  '#888780'
}

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': COLORS['bg'], 'axes.facecolor': COLORS['card'],
    'text.color': COLORS['text'], 'axes.labelcolor': COLORS['text'],
    'xtick.color': COLORS['muted'], 'ytick.color': COLORS['muted'],
})

fig = plt.figure(figsize=(18, 14), facecolor=COLORS['bg'])
fig.suptitle('Customer Churn Analysis Dashboard', fontsize=22, fontweight='bold',
             color=COLORS['text'], y=0.97, x=0.5)
fig.text(0.5, 0.945, 'Telecom Dataset  |  1,000 Customers  |  Logistic Regression Model',
         ha='center', fontsize=12, color=COLORS['muted'])

# ------ KPI CARDS ------
total = len(df)
churned = (df['Churn'] == 'Yes').sum()
churn_pct = churned / total * 100

kpis = [
    ('Total Customers',   f'{total:,}',          COLORS['blue']),
    ('Churned Customers', f'{churned:,}',         COLORS['coral']),
    ('Churn Rate',        f'{churn_pct:.1f}%',    COLORS['coral']),
    ('Model Accuracy',    f'{accuracy:.1f}%',     COLORS['teal']),
]
for i, (label, val, color) in enumerate(kpis):
    ax_kpi = fig.add_axes([0.04 + i * 0.24, 0.87, 0.20, 0.055])
    ax_kpi.set_facecolor(COLORS['card'])
    for spine in ax_kpi.spines.values():
        spine.set_visible(True); spine.set_linewidth(0.8); spine.set_edgecolor('#D3D1C7')
    ax_kpi.set_xticks([]); ax_kpi.set_yticks([])
    ax_kpi.text(0.5, 0.72, label, ha='center', va='center',
                transform=ax_kpi.transAxes, fontsize=9.5, color=COLORS['muted'])
    ax_kpi.text(0.5, 0.25, val, ha='center', va='center',
                transform=ax_kpi.transAxes, fontsize=18, fontweight='bold', color=color)

# ------ CHART 1: Churn Distribution (Donut) ------
ax1 = fig.add_axes([0.04, 0.54, 0.20, 0.29])
ax1.set_facecolor(COLORS['card'])
wedges, texts, autotexts = ax1.pie(
    churn_counts.values, labels=churn_counts.index,
    autopct='%1.1f%%', colors=[COLORS['coral'], COLORS['teal']],
    startangle=90, pctdistance=0.75,
    wedgeprops={'edgecolor': COLORS['card'], 'linewidth': 3, 'width': 0.6}
)
for t in texts: t.set_fontsize(10); t.set_color(COLORS['muted'])
for at in autotexts: at.set_fontsize(10); at.set_color(COLORS['card']); at.set_fontweight('bold')
ax1.set_title('Churn Distribution', fontsize=13, fontweight='bold',
              color=COLORS['text'], pad=12, loc='left')

# ------ CHART 2: Churn by Contract Type ------
ax2 = fig.add_axes([0.30, 0.54, 0.28, 0.29])
ax2.set_facecolor(COLORS['card'])
bar_colors = [COLORS['coral'], COLORS['amber'], COLORS['teal']]
bars2 = ax2.bar(churn_by_contract.index, churn_by_contract.values,
                color=bar_colors, width=0.5, edgecolor='none')
for bar, val in zip(bars2, churn_by_contract.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', fontsize=9, color=COLORS['text'])
ax2.set_title('Churn Rate by Contract Type', fontsize=13, fontweight='bold',
              color=COLORS['text'], pad=12, loc='left')
ax2.set_ylabel('Churn Rate (%)', fontsize=9)
ax2.yaxis.grid(True, color='#EBEBEB', linewidth=0.5)
ax2.tick_params(axis='both', length=0)
for spine in ['left', 'bottom']:
    ax2.spines[spine].set_visible(True)
    ax2.spines[spine].set_color('#D3D1C7')
    ax2.spines[spine].set_linewidth(0.5)

# ------ CHART 3: Churn by Tenure ------
ax3 = fig.add_axes([0.64, 0.54, 0.33, 0.29])
ax3.set_facecolor(COLORS['card'])
tenure_colors = [COLORS['coral'] if v > 30 else COLORS['teal']
                 for v in churn_by_tenure.values]
bars3 = ax3.bar(churn_by_tenure.index.astype(str), churn_by_tenure.values,
                color=tenure_colors, width=0.55, edgecolor='none')
for bar, val in zip(bars3, churn_by_tenure.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', fontsize=9, color=COLORS['text'])
ax3.set_title('Churn Rate by Customer Tenure', fontsize=13, fontweight='bold',
              color=COLORS['text'], pad=12, loc='left')
ax3.set_ylabel('Churn Rate (%)', fontsize=9)
ax3.yaxis.grid(True, color='#EBEBEB', linewidth=0.5)
ax3.tick_params(axis='both', length=0)
for spine in ['left', 'bottom']:
    ax3.spines[spine].set_visible(True)
    ax3.spines[spine].set_color('#D3D1C7')
    ax3.spines[spine].set_linewidth(0.5)

# ------ CHART 4: Monthly Charges Histogram ------
ax4 = fig.add_axes([0.04, 0.13, 0.28, 0.34])
ax4.set_facecolor(COLORS['card'])
churn_yes = df[df['Churn'] == 'Yes']['MonthlyCharges']
churn_no  = df[df['Churn'] == 'No']['MonthlyCharges']
ax4.hist(churn_no,  bins=20, alpha=0.7, color=COLORS['teal'],  label='No Churn', edgecolor='none')
ax4.hist(churn_yes, bins=20, alpha=0.7, color=COLORS['coral'], label='Churned',  edgecolor='none')
ax4.set_title('Monthly Charges Distribution', fontsize=13, fontweight='bold',
              color=COLORS['text'], pad=12, loc='left')
ax4.set_xlabel('Monthly Charges ($)', fontsize=9)
ax4.set_ylabel('Number of Customers', fontsize=9)
ax4.legend(fontsize=9)
ax4.yaxis.grid(True, color='#EBEBEB', linewidth=0.5)
ax4.tick_params(axis='both', length=0)
for spine in ['left', 'bottom']:
    ax4.spines[spine].set_visible(True)
    ax4.spines[spine].set_color('#D3D1C7')
    ax4.spines[spine].set_linewidth(0.5)

# ------ CHART 5: Churn by Internet Service ------
ax5 = fig.add_axes([0.39, 0.13, 0.25, 0.34])
ax5.set_facecolor(COLORS['card'])
inet_colors = [COLORS['coral'] if v > 30 else COLORS['teal']
               for v in churn_by_internet.values]
bars5 = ax5.barh(churn_by_internet.index, churn_by_internet.values,
                 color=inet_colors, height=0.45, edgecolor='none')
for bar, val in zip(bars5, churn_by_internet.values):
    ax5.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
             f'{val:.1f}%', va='center', fontsize=9, color=COLORS['text'])
ax5.set_title('Churn Rate by\nInternet Service', fontsize=13, fontweight='bold',
              color=COLORS['text'], pad=12, loc='left')
ax5.set_xlabel('Churn Rate (%)', fontsize=9)
for spine in ax5.spines.values(): spine.set_visible(False)
ax5.tick_params(axis='both', length=0)
ax5.xaxis.grid(True, color='#EBEBEB', linewidth=0.5)

# ------ CHART 6: Confusion Matrix ------
ax6 = fig.add_axes([0.70, 0.13, 0.27, 0.34])
ax6.set_facecolor(COLORS['card'])
cm_colors = [[COLORS['teal'], COLORS['coral']], [COLORS['coral'], COLORS['teal']]]
for i in range(2):
    for j in range(2):
        ax6.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                     facecolor=cm_colors[i][j], alpha=0.3,
                                     edgecolor='white', linewidth=2))
        ax6.text(j, i, str(cm[i][j]), ha='center', va='center',
                 fontsize=20, fontweight='bold', color=COLORS['text'])
ax6.set_xlim(-0.5, 1.5); ax6.set_ylim(-0.5, 1.5)
ax6.set_xticks([0, 1]); ax6.set_yticks([0, 1])
ax6.set_xticklabels(['Predicted\nNo Churn', 'Predicted\nChurn'], fontsize=9)
ax6.set_yticklabels(['Actual\nNo Churn', 'Actual\nChurn'], fontsize=9)
ax6.set_title(f'Confusion Matrix\n(Accuracy: {accuracy:.1f}%)', fontsize=13,
              fontweight='bold', color=COLORS['text'], pad=12, loc='left')
for spine in ax6.spines.values(): spine.set_visible(False)
ax6.tick_params(length=0)

fig.text(
    0.5, 0.04,
    'Data Source: Telco Customer Churn Dataset  |  Model: Logistic Regression  |  Tools: Python, Pandas, Scikit-learn',
    ha='center', fontsize=9, color=COLORS['muted']
)


# ============================================================
# STEP 7: SAVE THE DASHBOARD
# ============================================================
plt.savefig(
    'churn_dashboard.png',
    dpi=150, bbox_inches='tight',
    facecolor=COLORS['bg'], edgecolor='none'
)
print(f"\nDashboard saved as 'churn_dashboard.png'")
print(f"Model Accuracy: {accuracy:.1f}%")
print("Upload to GitHub!")


# ============================================================
# KEY BUSINESS FINDINGS (write these in your README)
# ============================================================
print("\n=== BUSINESS FINDINGS ===")
print(f"1. Month-to-month customers churn at {churn_by_contract.iloc[0]:.1f}% vs {churn_by_contract.iloc[-1]:.1f}% for 2-year contracts")
print(f"2. New customers (0-12 months) have the highest churn rate: {churn_by_tenure.iloc[0]:.1f}%")
print(f"3. Fiber optic customers churn more than DSL customers")
print(f"4. Churned customers pay ${avg_charges['Yes']:.0f}/month vs ${avg_charges['No']:.0f}/month for retained customers")
print(f"5. Logistic Regression model predicts churn with {accuracy:.1f}% accuracy")

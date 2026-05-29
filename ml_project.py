"""
Predictive Modeling Using Machine Learning
==========================================
Dataset  : healthcare_dataset.csv (55,500 patient records)
Target   : Test Results (Normal / Abnormal / Inconclusive)
Models   : Logistic Regression, Decision Tree, Random Forest
Libraries: Scikit-learn, Pandas, Matplotlib, Seaborn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection    import train_test_split
from sklearn.preprocessing      import LabelEncoder, StandardScaler
from sklearn.linear_model       import LogisticRegression
from sklearn.tree               import DecisionTreeClassifier
from sklearn.ensemble           import RandomForestClassifier
from sklearn.metrics            import (accuracy_score, classification_report,
                                        confusion_matrix, roc_curve, auc)
from sklearn.preprocessing      import label_binarize

# ── Colours ───────────────────────────────────────────────────────────────────
BG     = '#0F1923'
AX_BG  = '#1A2535'
TC     = '#E8EDF2'
PALETTE = ['#2EC4B6', '#FF6B6B', '#FFE66D', '#A8DADC', '#457B9D', '#1D3557']

def style(ax, title):
    ax.set_facecolor(AX_BG)
    ax.tick_params(colors=TC, labelsize=9)
    ax.xaxis.label.set_color(TC)
    ax.yaxis.label.set_color(TC)
    ax.set_title(title, fontsize=11, fontweight='bold', color=TC, pad=8)
    for sp in ax.spines.values(): sp.set_edgecolor('#2A3A50')
    ax.grid(color='#2A3A50', linestyle='--', alpha=0.4)

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & CLEAN
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 58)
print("  HEALTHCARE ML — PREDICTIVE MODELING REPORT")
print("=" * 58)

df = pd.read_csv('healthcare_dataset.csv')

# Basic cleaning (same as Project 1)
df['Name']             = df['Name'].str.title()
df.drop_duplicates(inplace=True)
df['Billing Amount']   = df['Billing Amount'].abs()
df['Date of Admission']= pd.to_datetime(df['Date of Admission'])
df['Discharge Date']   = pd.to_datetime(df['Discharge Date'])
df['Length of Stay']   = (df['Discharge Date'] - df['Date of Admission']).dt.days

print(f"  Dataset shape  : {df.shape[0]:,} rows × {df.shape[1]} cols")
print(f"  Target classes : {df['Test Results'].unique().tolist()}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
le = LabelEncoder()

df['Gender_enc']            = le.fit_transform(df['Gender'])
df['Blood Type_enc']        = le.fit_transform(df['Blood Type'])
df['Medical Condition_enc'] = le.fit_transform(df['Medical Condition'])
df['Insurance_enc']         = le.fit_transform(df['Insurance Provider'])
df['Admission_enc']         = le.fit_transform(df['Admission Type'])
df['Medication_enc']        = le.fit_transform(df['Medication'])

FEATURES = ['Age', 'Billing Amount', 'Length of Stay', 'Room Number',
            'Gender_enc', 'Blood Type_enc', 'Medical Condition_enc',
            'Insurance_enc', 'Admission_enc', 'Medication_enc']

X = df[FEATURES]
y = le.fit_transform(df['Test Results'])          # 0=Abnormal,1=Inconclusive,2=Normal
classes = le.classes_

# ══════════════════════════════════════════════════════════════════════════════
# 3. TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler  = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"  Training samples : {len(X_train):,}")
print(f"  Testing  samples : {len(X_test):,}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 4. TRAIN MODELS
# ══════════════════════════════════════════════════════════════════════════════
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, max_depth=8,
                                                  random_state=42, n_jobs=-1),
}

results = {}
print("  Model Accuracies:")
print("  " + "-" * 36)
for name, model in models.items():
    Xs = X_train_s if name == 'Logistic Regression' else X_train
    Xt = X_test_s  if name == 'Logistic Regression' else X_test
    model.fit(Xs, y_train)
    preds = model.predict(Xt)
    acc   = accuracy_score(y_test, preds)
    results[name] = {'model': model, 'preds': preds, 'acc': acc,
                     'X_test': Xt}
    print(f"  {name:<25}: {acc*100:.2f}%")

best_name = max(results, key=lambda k: results[k]['acc'])
print(f"\n  ✅ Best model: {best_name} ({results[best_name]['acc']*100:.2f}%)")
print("=" * 58)

# ══════════════════════════════════════════════════════════════════════════════
# 5. DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 16), facecolor=BG)
fig.suptitle('🤖  ML Predictive Modeling Dashboard — Healthcare',
             fontsize=24, color='white', fontweight='bold', y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.38)

# ── Chart 1: Model Accuracy Comparison ───────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
names = list(results.keys())
accs  = [results[n]['acc'] * 100 for n in names]
short = ['Log. Reg.', 'Dec. Tree', 'Rnd Forest']
bars  = ax1.bar(short, accs, color=PALETTE[:3], edgecolor=BG, width=0.5)
ax1.set_ylim(0, 100)
for bar, val in zip(bars, accs):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.5,
             f'{val:.1f}%', ha='center', color=TC, fontsize=10, fontweight='bold')
style(ax1, 'Model Accuracy Comparison')
ax1.set_ylabel('Accuracy (%)')

# ── Chart 2: Confusion Matrix — Best Model ───────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
cm = confusion_matrix(y_test, results[best_name]['preds'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
            xticklabels=classes, yticklabels=classes,
            linewidths=0.5, annot_kws={'size': 10, 'weight': 'bold'})
ax2.set_facecolor(AX_BG)
ax2.tick_params(colors=TC, labelsize=9)
ax2.xaxis.label.set_color(TC); ax2.yaxis.label.set_color(TC)
ax2.set_title(f'Confusion Matrix\n({best_name})', fontsize=11,
              fontweight='bold', color=TC)
ax2.set_xlabel('Predicted'); ax2.set_ylabel('Actual')

# ── Chart 3: ROC Curves — Best Model ─────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_facecolor(AX_BG)
best_model = results[best_name]['model']
X_t        = results[best_name]['X_test']
y_bin      = label_binarize(y_test, classes=[0, 1, 2])
y_prob     = best_model.predict_proba(X_t)
for i, (cls, col) in enumerate(zip(classes, PALETTE)):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
    roc_auc     = auc(fpr, tpr)
    ax3.plot(fpr, tpr, color=col, lw=2, label=f'{cls} (AUC={roc_auc:.2f})')
ax3.plot([0,1],[0,1], 'w--', lw=1, alpha=0.4)
ax3.legend(fontsize=8, facecolor=AX_BG, labelcolor=TC)
style(ax3, f'ROC Curves — {best_name}')
ax3.set_xlabel('False Positive Rate')
ax3.set_ylabel('True Positive Rate')

# ── Chart 4: Feature Importance (Random Forest) ───────────────────────────────
ax4 = fig.add_subplot(gs[1, :2])
rf_model    = results['Random Forest']['model']
importances = rf_model.feature_importances_
feat_df     = pd.DataFrame({'Feature': FEATURES, 'Importance': importances})
feat_df     = feat_df.sort_values('Importance')
bars4 = ax4.barh(feat_df['Feature'], feat_df['Importance'],
                 color=PALETTE[4], edgecolor=BG)
for bar, val in zip(bars4, feat_df['Importance']):
    ax4.text(val + 0.002, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', color=TC, fontsize=8)
style(ax4, 'Feature Importance — Random Forest')
ax4.set_xlabel('Importance Score')

# ── Chart 5: Prediction Distribution ─────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
pred_counts = pd.Series(results[best_name]['preds']).map(
    {i: c for i, c in enumerate(classes)}).value_counts()
wedges, texts, autotexts = ax5.pie(
    pred_counts, labels=pred_counts.index, autopct='%1.1f%%',
    colors=PALETTE[:3], startangle=90,
    wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2),
    pctdistance=0.75)
for t in texts:    t.set_color(TC); t.set_fontsize(10)
for at in autotexts: at.set_color(BG); at.set_fontweight('bold')
ax5.set_facecolor(AX_BG)
ax5.set_title('Predicted Class Distribution', fontsize=11,
              fontweight='bold', color=TC)

# ── Chart 6: Classification Report Heatmap ───────────────────────────────────
ax6 = fig.add_subplot(gs[2, :2])
report = classification_report(y_test, results[best_name]['preds'],
                                target_names=classes, output_dict=True)
report_df = pd.DataFrame(report).T.drop(['accuracy','macro avg','weighted avg'])
report_df  = report_df[['precision','recall','f1-score']].astype(float)
sns.heatmap(report_df, annot=True, fmt='.2f', cmap='YlGn', ax=ax6,
            linewidths=0.5, annot_kws={'size': 11, 'weight': 'bold'},
            vmin=0, vmax=1)
ax6.set_facecolor(AX_BG)
ax6.tick_params(colors=TC, labelsize=10)
ax6.xaxis.label.set_color(TC); ax6.yaxis.label.set_color(TC)
ax6.set_title(f'Classification Report — {best_name}',
              fontsize=11, fontweight='bold', color=TC)

# ── Chart 7: KPI Panel ────────────────────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 2])
ax7.set_facecolor(AX_BG); ax7.axis('off')
ax7.set_title('Model Summary', fontsize=11, fontweight='bold', color=TC)
kpis = [
    ("Best Model",      best_name.replace(' ', '\n')),
    ("Accuracy",        f"{results[best_name]['acc']*100:.2f}%"),
    ("Train Samples",   f"{len(X_train):,}"),
    ("Test Samples",    f"{len(X_test):,}"),
    ("Features Used",   str(len(FEATURES))),
    ("Target Classes",  "3"),
]
for i, (label, val) in enumerate(kpis):
    y_pos = 0.88 - i * 0.15
    ax7.text(0.05, y_pos, label, transform=ax7.transAxes,
             color='#8899AA', fontsize=9)
    ax7.text(0.95, y_pos, val, transform=ax7.transAxes,
             color=PALETTE[i % len(PALETTE)], fontsize=10,
             fontweight='bold', ha='right')

plt.savefig('ml_dashboard.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("\n✅  Dashboard saved → ml_dashboard.png")

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# ─────────────────────────────────────────────
# 1. تحميل الداتا النظيفة
# ─────────────────────────────────────────────
df = pd.read_csv('ramadan_dataset_cleaned.csv')

# ─────────────────────────────────────────────
# 2. تحويل ramadan_role إلى أرقام
# ─────────────────────────────────────────────
le = LabelEncoder()
df['ramadan_role_encoded'] = le.fit_transform(df['ramadan_role'])

print("🏷️  Class Mapping:")
for i, cls in enumerate(le.classes_):
    count = (df['ramadan_role'] == cls).sum()
    print(f"   {i} → {cls:40s} ({count} rows)")

# ─────────────────────────────────────────────
# 3. حساب Class Weights تلقائياً
# ─────────────────────────────────────────────
classes = np.unique(df['ramadan_role_encoded'])

weights = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=df['ramadan_role_encoded']
)

class_weight_dict = dict(zip(classes, weights))

print("\n⚖️  Class Weights (كلما كانت الفئة أقل، وزنها أعلى):")
for cls_id, w in class_weight_dict.items():
    cls_name = le.classes_[cls_id]
    count    = (df['ramadan_role_encoded'] == cls_id).sum()
    bar      = "█" * int(w * 5)
    print(f"   {cls_name:40s} | weight={w:.3f}  {bar}  (n={count})")

# ─────────────────────────────────────────────
# 4. كيف تستخدمها في أي موديل sklearn
# ─────────────────────────────────────────────
print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🤖  كيف تحطها في الموديل:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Random Forest
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(class_weight=class_weight_dict)

# Logistic Regression
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(class_weight=class_weight_dict)

# SVM
from sklearn.svm import SVC
model = SVC(class_weight=class_weight_dict)

# XGBoost — يحتاج scale_pos_weight بدل class_weight
# راجع القسم 5 أدناه
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")

# ─────────────────────────────────────────────
# 5. مثال كامل: Random Forest مع Class Weights
# ─────────────────────────────────────────────
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Features رقمية فقط
feature_cols = ['calories', 'protein_g', 'fat_g', 'carbs_g',
                'fiber_g', 'sugars_g', 'sodium_mg', 'grams']

X = df[feature_cols].fillna(0)
y = df['ramadan_role_encoded']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ❌ بدون class weights
model_unbalanced = RandomForestClassifier(n_estimators=100, random_state=42)
model_unbalanced.fit(X_train, y_train)

# ✅ مع class weights
model_balanced = RandomForestClassifier(
    n_estimators=100,
    class_weight=class_weight_dict,
    random_state=42
)
model_balanced.fit(X_train, y_train)

print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("❌ بدون Class Weights:")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print(classification_report(
    y_test,
    model_unbalanced.predict(X_test),
    target_names=le.classes_
))

print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("✅ مع Class Weights:")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print(classification_report(
    y_test,
    model_balanced.predict(X_test),
    target_names=le.classes_
))

# ─────────────────────────────────────────────
# 6. حفظ الـ weights لاستخدامها لاحقاً
# ─────────────────────────────────────────────
weights_df = pd.DataFrame({
    'class_id'    : list(class_weight_dict.keys()),
    'class_name'  : [le.classes_[i] for i in class_weight_dict.keys()],
    'weight'      : list(class_weight_dict.values()),
    'sample_count': [int((df['ramadan_role_encoded'] == i).sum())
                     for i in class_weight_dict.keys()]
})
weights_df.to_csv('ramadan_class_weights.csv', index=False)
print("\n✅ Saved: ramadan_class_weights.csv")
print(weights_df.to_string(index=False))
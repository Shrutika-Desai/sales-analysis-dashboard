import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import time

def train_revenue_model(df):
    print("\n🤖 Training ML Model...")

    try:
        pdf = df.sample(100000).to_pandas()
    except:
        pdf = df.sample(100000)

    le = LabelEncoder()
    for col in ["region", "product", "category", "channel"]:
        pdf[col] = le.fit_transform(pdf[col])

    features = ["region", "product", "category", "channel",
                "quantity", "unit_price", "discount", "customer_age"]

    X = pdf[features]
    y = pdf["revenue"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    start = time.time()
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"✅ Training done in {time.time()-start:.1f}s")
    print(f"   R² Score : {r2:.4f}")
    print(f"   MAE      : ₹{mae:,.0f}")

    return model
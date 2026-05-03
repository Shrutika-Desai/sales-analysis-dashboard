import pandas as pd
import numpy as np
import os

print("Generating dataset...")

os.makedirs("data", exist_ok=True)
np.random.seed(42)
n = 500_000

regions    = ["North", "South", "East", "West", "Central"]
products   = ["Laptop", "Mobile", "Tablet", "Monitor", "Keyboard", "Mouse", "Headphones"]
categories = ["Electronics", "Accessories", "Peripherals"]
channels   = ["Online", "Offline", "Distributor"]

data = {
    "transaction_id" : np.arange(1, n + 1),
    "date"           : pd.date_range(start="2022-01-01", periods=n, freq="1min"),
    "region"         : np.random.choice(regions, n),
    "product"        : np.random.choice(products, n),
    "category"       : np.random.choice(categories, n),
    "channel"        : np.random.choice(channels, n),
    "quantity"       : np.random.randint(1, 20, n),
    "unit_price"     : np.random.uniform(500, 80000, n).round(2),
    "discount"       : np.random.uniform(0, 0.4, n).round(2),
    "customer_age"   : np.random.randint(18, 70, n),
    "customer_rating": np.random.randint(1, 6, n),
}

df = pd.DataFrame(data)
df["revenue"] = (df["quantity"] * df["unit_price"] * (1 - df["discount"])).round(2)
df.to_csv("data/sales_data.csv", index=False)

print(f"✅ Done! {len(df):,} rows saved to data/sales_data.csv")
print(df.head())
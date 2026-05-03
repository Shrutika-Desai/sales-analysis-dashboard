import pandas as pd
from src.analysis import revenue_by_region, top_products, monthly_trend
from src.model import train_revenue_model

print("=" * 45)
print("  Sales Analysis — GPU/CPU Pipeline")
print("=" * 45)

# Load data
print("\n📂 Loading data...")
df = pd.read_csv("data/sales_data.csv", parse_dates=["date"])
print(f"✅ Loaded {len(df):,} rows")

# Run analysis
print("\n📊 Running analysis...")
revenue_by_region(df)
top_products(df)
monthly_trend(df)

# Train model
train_revenue_model(df)

print("\n✅ All done! Charts saved in output/charts/")
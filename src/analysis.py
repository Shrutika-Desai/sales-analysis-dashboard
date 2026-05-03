import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("output/charts", exist_ok=True)

def to_pandas(df):
    try:
        return df.to_pandas()
    except:
        return df

def revenue_by_region(df):
    result = df.groupby("region")["revenue"].sum().sort_values(ascending=False)
    pdf = to_pandas(result).reset_index()
    plt.figure(figsize=(8, 5))
    sns.barplot(data=pdf, x="region", y="revenue", palette="viridis")
    plt.title("Revenue by Region")
    plt.tight_layout()
    plt.savefig("output/charts/revenue_by_region.png")
    plt.close()
    print("✅ revenue_by_region.png saved")

def top_products(df):
    result = df.groupby("product")["revenue"].sum().sort_values(ascending=False)
    pdf = to_pandas(result).reset_index()
    plt.figure(figsize=(10, 5))
    sns.barplot(data=pdf, x="product", y="revenue", palette="magma")
    plt.title("Revenue by Product")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("output/charts/top_products.png")
    plt.close()
    print("✅ top_products.png saved")

def monthly_trend(df):
    import pandas as pd
    pdf = to_pandas(df)
    pdf["month"] = pd.to_datetime(pdf["date"]).dt.month
    result = pdf.groupby("month")["revenue"].sum().reset_index()
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=result, x="month", y="revenue", marker="o")
    plt.title("Monthly Revenue Trend")
    plt.tight_layout()
    plt.savefig("output/charts/monthly_trend.png")
    plt.close()
    print("✅ monthly_trend.png saved")
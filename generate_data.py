
import pandas as pd
import numpy as np

np.random.seed(42)

products = {
    "Laptop": ("Electronics", 35, 120, 45000),
    "Mobile": ("Electronics", 50, 180, 15000),
    "Mouse": ("Accessories", 20, 300, 500),
    "Keyboard": ("Accessories", 25, 250, 1200),
    "Monitor": ("Electronics", 15, 90, 8500)
}

dates = pd.date_range(
    start="2026-01-01",
    periods=180,
    freq="D"
)

rows = []

for product, (category, base, stock, price) in products.items():

    for i, date in enumerate(dates):

        weekly_pattern = 1 + 0.25 * np.sin(
            2 * np.pi * i / 7
        )

        monthly_pattern = 1 + 0.20 * np.sin(
            2 * np.pi * i / 30
        )

        trend = 1 + (i / 180) * 0.15

        random_variation = np.random.normal(0, base * 0.18)

        sales = max(
            0,
            int(
                base * weekly_pattern *
                monthly_pattern * trend +
                random_variation
            )
        )

        rows.append([
            date,
            product,
            category,
            sales,
            stock,
            price
        ])

df = pd.DataFrame(
    rows,
    columns=[
        "Date",
        "Product",
        "Category",
        "Sales",
        "Current Stock",
        "Unit Price"
    ]
)

df.to_csv("inventory_data.csv", index=False)

print("Dataset created successfully!")
print("Total records:", len(df))
print(df.head())

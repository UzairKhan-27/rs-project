import pandas as pd

# Adjust path as needed
ratings = pd.read_csv(
    "ratings.dat",
    sep="::",
    engine="python",
    header=None,
    names=["user_id", "item_id", "rating", "timestamp"]
)

print(ratings.head())
print(len(ratings))  # should be ~1,000,209

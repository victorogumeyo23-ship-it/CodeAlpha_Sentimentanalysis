import pandas as pd
import matplotlib.pyplot as plt

# Load sentiment results
df = pd.read_csv("data/sentiment_results.csv")

# Count sentiments
sentiment_counts = df["Sentiment"].value_counts()

# Plot bar chart
plt.figure()
sentiment_counts.plot(kind="bar")
plt.title("Sentiment Distribution of Amazon Reviews")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.show()

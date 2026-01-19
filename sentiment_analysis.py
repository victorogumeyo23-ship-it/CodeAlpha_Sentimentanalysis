import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download VADER lexicon
nltk.download('vader_lexicon')

# Load dataset
df = pd.read_csv("data/amazon_reviews.csv")

# Remove missing values
df.dropna(inplace=True)

# Initialize VADER analyzer
analyzer = SentimentIntensityAnalyzer()

# Sentiment classification function
def analyze_sentiment(text):
    score = analyzer.polarity_scores(text)['compound']
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

# Apply sentiment analysis
df["Sentiment"] = df["review_text"].apply(analyze_sentiment)

# Save processed data
df.to_csv("data/sentiment_results.csv", index=False)

# Display sentiment counts
print("Sentiment Analysis Results:")
print(df["Sentiment"].value_counts())

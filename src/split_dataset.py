import pandas as pd
from sklearn.model_selection import train_test_split

labels = pd.read_csv("dataset/labels.csv")

train, test = train_test_split(labels, test_size=0.2, random_state=42)

train.to_csv("dataset/videos/train_labels.csv", index=False)
test.to_csv("dataset/videos/test_labels.csv", index=False)

print("Dataset split completed")
print("Training samples:", len(train))
print("Testing samples:", len(test))
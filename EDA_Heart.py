import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def load_data():
    return pd.read_csv("N:/Python with Data Science/DS Final Project/Heart Disease - Classification/heart.csv")


def data_overview(df):
    print("First 5 rows:\n", df.head())
    print("\nShape:", df.shape)
    print("\nColumns:\n", df.columns)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nSummary:\n", df.describe())


def clean_data(df):
    df = df.drop_duplicates()
    df.to_csv("heart_cleaned.csv", index=False)
    print("\nheart_cleaned.csv saved successfully")
    return df


def plot_target_distribution(df):
    plt.figure(figsize=(6, 4))
    sns.countplot(x="target", data=df)
    plt.title("Target Distribution")
    plt.show()


def plot_boxplot(df):
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df)
    plt.xticks(rotation=90)
    plt.title("Boxplot of Features")
    plt.show()


def plot_heatmap(df):
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()


def main():
    df = load_data()
    data_overview(df)
    df = clean_data(df)
    plot_target_distribution(df)
    plot_boxplot(df)
    plot_heatmap(df)


if __name__ == "__main__":
    main()

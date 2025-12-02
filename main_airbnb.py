import os
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report


def clean_data_base(df):
    df.replace("nan", np.nan, inplace=True)
    df.dropna(how="all", inplace=True)
    if "price" in df.columns:
        df["price"] = (df["price"].astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float))
    return df


def analyse_price_distribution(df, price=2000):
    """Histogram and boxplot of prices"""
    df_price = df[df["price"].notna() & (df["price"] < price)]

    mean_price = df_price["price"].mean()
    median_price = df_price["price"].median()

    plt.figure(figsize=(10, 5))
    plt.hist(df_price["price"], bins=50, edgecolor="k", alpha=0.7)

    plt.axvline(mean_price, color="red", linestyle="--", linewidth=2, label=f"Mean = {mean_price:.2f}$")
    plt.axvline(median_price, color="blue", linestyle="-.", linewidth=2, label=f"Median = {median_price:.2f}$")

    plt.xlabel("Price ($)")
    plt.ylabel("Number of listings")
    plt.title(f"Price distribution (limited to ${price})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.show()

def analyse_price_by_property_type(df,numbre=15):
    """Average and median price by property type (top 10)"""
    if "property_type" in df.columns and "price" in df.columns:
        stats = df.groupby("property_type")["price"].agg(["mean", "median"])
        stats = stats.sort_values("mean", ascending=False).head(numbre)
        ax = stats["mean"].plot( kind="bar", figsize=(10, 5), color="orange",edgecolor="k", label="Average price" )
        for i, (idx, row) in enumerate(stats.iterrows()):
            ax.text(i, row["mean"] + 10, f"{row['median']:.0f}$",
                    ha="center", va="bottom", fontsize=9, color="blue", fontweight="bold")
        plt.ylabel("Price ($)")
        plt.title(f"Top {numbre} Most Expensive Property Types\n(Average with Median displayed)")
        plt.xticks(rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        plt.show()


def analyse_availability(df):
    """Histogram of annual availability by apartment type"""
    if "availability_365" in df.columns and "room_type" in df.columns:
        plt.figure(figsize=(10, 6))
        room_types = df["room_type"].unique()
        for room in room_types:
            avail_data = df[df["room_type"] == room]["availability_365"].dropna()
            plt.hist(avail_data, bins=30, alpha=0.6, label=room, edgecolor="k")
        plt.xlabel("Availability (days per year)")
        plt.ylabel("Number of listings")
        plt.title("Distribution of annual availability by apartment type")
        plt.legend(title="Apartment type")
        plt.show()

def analyse_geographical_distribution(df, price=8000):
    """Map of listings colored by price with enhanced color gradient and log scale"""
    df_geo = df.dropna(subset=["latitude", "longitude", "price"])
    df_geo = df_geo[df_geo["price"] < price]
    plt.figure(figsize=(8, 6))
    sc = plt.scatter( df_geo["longitude"], df_geo["latitude"], alpha=0.7,  s=12,c=df_geo["price"],cmap="turbo", norm=LogNorm(vmin=df_geo["price"].min(), vmax=df_geo["price"].max()))
    plt.colorbar(sc, label="Price ($) [log scale]")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(f"Geographical distribution of listings (colored by price, max {price} $)")
    plt.grid(True)
    plt.show()

def analyse_superhost_impact(df):
    """Compare average and median price, and rating between Superhosts and non-Superhosts"""
    if "host_is_superhost" in df.columns and "price" in df.columns:
        q99 = df["price"].quantile(0.99)
        df_filtered = df[df["price"] < q99]

        stats_mean = df_filtered.groupby("host_is_superhost")[["price", "review_scores_rating"]].mean()
        stats_median = df_filtered.groupby("host_is_superhost")[["price"]].median()
        stats = stats_mean.copy()
        stats["median_price"] = stats_median["price"]

        stats[["price", "review_scores_rating"]].plot(kind="bar", figsize=(7, 5))
        plt.title("Impact of Superhost status on average price and rating")
        plt.ylabel("Average value")
        plt.xticks(rotation=0)
        plt.show()
        print("Statistics including median price:")
        print(stats)

def analyse_host_response_acceptance(df):
    """Compare host response and acceptance rates with review ratings, highlighting Superhosts"""
    if ("host_response_rate" in df.columns and "host_acceptance_rate" in df.columns and "review_scores_rating" in df.columns ):
        for col in ["host_response_rate", "host_acceptance_rate"]:
            df[col] = (df[col].astype(str).str.replace("%", "", regex=False).replace("nan", np.nan).astype(float) )

        if "host_is_superhost" in df.columns:
            df["host_is_superhost"] = df["host_is_superhost"].astype(str).str.lower()
            df["color"] = df["host_is_superhost"].map({"t": "blue", "f": "red"})
            df["color"] = df["color"].fillna("gray")  # safe for pandas 3.0
        else:
            df["color"] = "blue"
        clean_df = df.dropna( subset=["host_response_rate", "host_acceptance_rate", "review_scores_rating"])
        plt.figure(figsize=(8, 5))
        plt.scatter(clean_df["host_response_rate"], clean_df["review_scores_rating"],alpha=0.6, c=clean_df["color"].tolist(), edgecolor="k", )
        plt.xlabel("Host Response Rate (%)")
        plt.ylabel("Review Score")
        plt.title("Host Response Rate vs Review Score")
        plt.grid(True)

        if "host_is_superhost" in df.columns:
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', label='Superhost', markerfacecolor='blue', markersize=8),
                Line2D([0], [0], marker='o', color='w', label='Normal Host', markerfacecolor='red', markersize=8),
                Line2D([0], [0], marker='o', color='w', label='Unknown', markerfacecolor='gray', markersize=8)
            ]
            plt.legend(handles=legend_elements, title="Host Type")
        plt.show()

        plt.figure(figsize=(8, 5))
        plt.scatter(clean_df["host_acceptance_rate"], clean_df["review_scores_rating"], alpha=0.6, c=clean_df["color"].tolist(),edgecolor="k", )
        plt.xlabel("Host Acceptance Rate (%)")
        plt.ylabel("Review Score")
        plt.title("Host Acceptance Rate vs Review Score")
        plt.grid(True)

        if "host_is_superhost" in df.columns:
            plt.legend(handles=legend_elements, title="Host Type")
        plt.show()

def analyse_price_by_neighbourhood(df):
    """Average and median price by neighbourhood (top 10, filtered by 99th percentile)"""
    if "neighbourhood_cleansed" in df.columns and "price" in df.columns:
        q99 = df["price"].quantile(0.99)
        df_filtered = df[df["price"] < q99]
        stats = df_filtered.groupby("neighbourhood_cleansed")["price"].agg(["mean", "median"])
        stats_sorted = stats.sort_values("mean", ascending=False).head(10)
        x = np.arange(len(stats_sorted))
        width = 0.35
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width/2, stats_sorted["mean"], width, label="Mean", color="teal", edgecolor="k")
        ax.bar(x + width/2, stats_sorted["median"], width, label="Median", color="orange", edgecolor="k")
        ax.set_ylabel("Price ($)")
        ax.set_xticks(x)
        ax.set_xticklabels(stats_sorted.index, rotation=10, ha="right")
        ax.set_title("Top 10 Most Expensive Neighbourhoods (Mean & Median)")
        ax.legend()

        plt.show()

def analyse_map_neighbourhood(df):
    """Geographical scatterplot colored by neighbourhood"""
    if "latitude" in df.columns and "longitude" in df.columns and "neighbourhood_cleansed" in df.columns:
        df_geo = df.dropna(subset=["latitude", "longitude", "neighbourhood_cleansed"])
        neighborhoods, codes = pd.factorize(df_geo["neighbourhood_cleansed"])
        plt.figure(figsize=(10, 8))
        sc = plt.scatter(df_geo["longitude"], df_geo["latitude"],alpha=0.4,s=5, c=neighborhoods, cmap="tab20", )
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.title("Geographical distribution of listings by neighbourhood")
        plt.grid(True)
        handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=sc.cmap(sc.norm(i)), markersize=6) for i in range(len(codes))]
        plt.legend(handles, codes,title="Neighbourhoods",bbox_to_anchor=(1.05, 1.1),loc="upper left",fontsize=6,title_fontsize=7,ncol=4 )
        plt.tight_layout()
        plt.subplots_adjust(right=0.40)  # réserve 25% à droite pour la légende
        plt.show()

def analyse_reviews_over_time(df):
    """Number of reviews per month over time"""
    if "last_review" not in df.columns:
        print("⚠️ Column 'last_review' not found.")
        return
    df_reviews = df.dropna(subset=["last_review"])
    df_reviews["last_review"] = pd.to_datetime(df_reviews["last_review"], errors="coerce")
    df_reviews = df_reviews.dropna(subset=["last_review"])
    reviews_by_month = df_reviews.groupby(df_reviews["last_review"].dt.to_period("M")).size()
    reviews_by_month.plot(kind="line", figsize=(12, 6), marker="o")
    plt.ylabel("Number of reviews")
    plt.xlabel("Date")
    plt.title("Number of reviews over time")
    plt.grid(True)
    plt.show()

def analyse_host_activity(df):
    """Number of hosts joining Airbnb per year"""
    if "host_since" not in df.columns:
        print("⚠️ Column 'host_since' not found.")
        return

    df_hosts = df.dropna(subset=["host_since"])
    df_hosts["host_since"] = pd.to_datetime(df_hosts["host_since"], errors="coerce")
    df_hosts = df_hosts.dropna(subset=["host_since"])

    hosts_by_year = df_hosts.groupby(df_hosts["host_since"].dt.year)["host_id"].nunique()

    hosts_by_year.plot(kind="bar", figsize=(10, 6), color="teal", edgecolor="k")
    plt.ylabel("Number of new hosts")
    plt.xlabel("Year")
    plt.title("New hosts joining Airbnb per year")
    plt.show()

def analyse_seasonality(df):
    """Displays the seasonality of reviews for 2023 and 2024"""
    if "last_review" not in df.columns:
        print("⚠️ Column 'last_review' not found.")
        return

    df_reviews = df.dropna(subset=["last_review"]).copy()
    df_reviews["last_review"] = pd.to_datetime(df_reviews["last_review"], errors="coerce")
    df_reviews = df_reviews.dropna(subset=["last_review"])

    # Extract year and month
    df_reviews["year"] = df_reviews["last_review"].dt.year
    df_reviews["month"] = df_reviews["last_review"].dt.month

    # Keep only 2023 and 2024
    df_reviews = df_reviews[df_reviews["year"].isin([2023, 2024])]

    # Count reviews by (year, month)
    seasonality = df_reviews.groupby(["year", "month"]).size().unstack(fill_value=0)

    # Plot both years
    plt.figure(figsize=(10, 6))
    for year in [2023, 2024]:
        if year in seasonality.index:
            plt.plot(seasonality.columns, seasonality.loc[year],
                     marker="o", label=str(year))

    plt.ylabel("Number of reviews")
    plt.xlabel("Month")
    plt.title("Seasonality of reviews (2023 vs 2024)")
    plt.xticks(range(1, 13))
    plt.legend(title="Year")
    plt.grid(True, alpha=0.3)
    plt.show()

def prepare_features(df, target, numeric_features, categorical_features):
    """Utility: preprocess data for ML"""
    df = df.dropna(subset=[target])  # drop rows without target

    # Keep only relevant columns
    cols = numeric_features + categorical_features + [target]
    df = df[cols].dropna()

    # Encode categorical variables
    for col in categorical_features:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    X = df[numeric_features + categorical_features]
    y = df[target]

    return X, y

def predict_popular(df):
    """Predict whether a listing is popular and visualize prediction quality"""

    df["popular"] = (df["number_of_reviews"] > df["number_of_reviews"].median()).astype(int)
    numeric_features = ["accommodates", "bedrooms", "beds", "price", "reviews_per_month"]
    categorical_features = ["room_type", "property_type"]
    X = df[numeric_features + categorical_features]
    y = df["popular"]
    X = pd.get_dummies(X, columns=categorical_features, drop_first=True)
    scaler = StandardScaler()
    X[numeric_features] = scaler.fit_transform(X[numeric_features])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_proba))
    print("Classification report:\n", classification_report(y_test, y_pred))

    importances = model.feature_importances_
    feature_names = X.columns
    feat_imp = pd.DataFrame({"feature": feature_names, "importance": importances})
    feat_imp = feat_imp.sort_values(by="importance", ascending=False).head(20)

    plt.figure(figsize=(10, 7))
    plt.barh(feat_imp["feature"][::-1], feat_imp["importance"][::-1], color="skyblue")
    plt.xlabel("Importance")
    plt.title("Top 20 Feature Importance (LightGBM)")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 6))

    correct = ((y_proba >= 0.5) & (y_test == 1)) | ((y_proba < 0.5) & (y_test == 0))
    incorrect = ~correct

    plt.scatter(
        np.arange(len(y_test))[correct],
        y_proba[correct],
        c="green",
        alpha=0.5,
        label="Correct predictions"
    )
    plt.scatter(
        np.arange(len(y_test))[incorrect],
        y_proba[incorrect],
        c="red",
        alpha=0.7,
        label="Incorrect predictions"
    )
    plt.axhline(0.5, color="blue", linestyle="--", label="Threshold 0.5")
    plt.xlabel("Sample index")
    plt.ylabel("Predicted probability of being popular")
    plt.title("Predicted Probabilities with Errors Highlighted")
    plt.legend(title="Legend")
    plt.show()

def regress_price_lgb(df):
    if "price" not in df.columns:
        print("⚠️ Column 'price' not found.")
        return

    q99 = df["price"].quantile(0.99)
    df = df[df["price"] < q99]

    numeric_features = ["accommodates", "bedrooms", "beds", "number_of_reviews"]
    categorical_features = ["room_type", "property_type"]

    X, y = prepare_features(df, "price", numeric_features, categorical_features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

    model = lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("💡 LightGBM Regression: Price Prediction")
    print("RMSE:", rmse)
    print("R²:", r2)

    importances = model.feature_importances_
    feature_names = numeric_features + categorical_features
    plt.figure(figsize=(8,5))
    plt.barh(feature_names, importances, color="orange")
    plt.xlabel("Importance")
    plt.title("Feature Importance (LightGBM)")
    plt.show()

    plt.figure(figsize=(7,7))
    plt.scatter(y_test, y_pred, alpha=0.3)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    plt.xlabel("Actual price ($)")
    plt.ylabel("Predicted price ($)")
    plt.title("Actual vs Predicted Prices (LightGBM)")
    plt.grid(True)
    plt.show()

def main():
    csv_file = os.path.join(os.path.dirname(__file__), "listings.csv")
    df = pd.read_csv(csv_file, low_memory=False)
    df_clean = clean_data_base(df)

    # === Step 1: Exploratory analysis ===
    analyse_price_distribution(df_clean)
    analyse_price_by_property_type(df_clean)
    analyse_geographical_distribution(df_clean)
    analyse_availability(df_clean)

    # === Step 2: Host Analysis ===
    analyse_superhost_impact(df_clean)
    analyse_host_response_acceptance(df_clean)

    # === Step 3: Geographical Analysis ===
    analyse_price_by_neighbourhood(df_clean)
    analyse_map_neighbourhood(df_clean)

    # === Step 4: Temporal Analysis ===
    analyse_reviews_over_time(df_clean)
    analyse_host_activity(df_clean)
    analyse_seasonality(df_clean)

    # === Step 5: Advanced Analysis (ML) ===
    regress_price_lgb(df_clean)
    predict_popular(df_clean)

if __name__ == "__main__":
    main()

# Inspect the distribution of diagnosis dates.

import pandas as pd

from epidemic_contact.config import INFECTION_FILE


def main() -> None:
    print("Loading infections...")
    infections_df = pd.read_csv(INFECTION_FILE, usecols=["anonymous_id", "date"])
    infections_df["date"] = pd.to_datetime(infections_df["date"], utc=True, errors="coerce")
    infections_df = infections_df.dropna(subset=["date"])

    print("Distribution of infection dates by month:")
    print(infections_df['date'].dt.to_period('M').value_counts().sort_index())

    print("\nDistribution of infection dates by 2-week periods (June to Oct):")
    mask = infections_df['date'] >= '2020-06-01'
    print(infections_df[mask]['date'].dt.to_period('W').value_counts().sort_index())


if __name__ == "__main__":
    main()

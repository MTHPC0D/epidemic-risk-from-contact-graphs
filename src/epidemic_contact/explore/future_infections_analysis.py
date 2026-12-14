# Analyze contacts of users diagnosed late in the study with bounded memory use.

import pandas as pd

from epidemic_contact.config import INFECTION_FILE, contact_files


def main() -> None:
    print("Loading infections...")
    infections_df = pd.read_csv(INFECTION_FILE, usecols=["anonymous_id", "date"])
    infections_df["date"] = pd.to_datetime(infections_df["date"], utc=True, errors="coerce")
    infections_df = infections_df.dropna(subset=["date"])
    infections_df["ts"] = infections_df["date"].astype("int64") // 10**9
    infections_dict = dict(zip(infections_df["anonymous_id"].astype(str), infections_df["ts"]))

    late_infections = infections_df[infections_df["date"] >= "2020-06-01"]
    late_ids = set(late_infections["anonymous_id"].astype(str))
    print(f"Total late infections (>= 2020-06-01): {len(late_infections)}")

    print("Loading contacts (memory efficient)...")
    cols = ["o_s", "contact_duration_sec", "src_device_id", "dst_device_id"]

    dfs_filtered = []
    months_counts = pd.Series(dtype=int)

    for f in contact_files():
        print(f"Processing {f.name}...")
        df = pd.read_csv(f, usecols=cols, dtype={"contact_duration_sec": "float32", "src_device_id": "str", "dst_device_id": "str"})
        df["ts"] = pd.to_datetime(df["o_s"], utc=True, format="ISO8601", errors="coerce").astype("int64") // 10**9
        df = df.dropna(subset=["ts"])
        df = df[df["contact_duration_sec"] > 0]

        m_counts = pd.to_datetime(df["ts"], unit="s").dt.to_period("M").value_counts()
        months_counts = months_counts.add(m_counts, fill_value=0)

        mask = df["src_device_id"].isin(late_ids) | df["dst_device_id"].isin(late_ids)
        dfs_filtered.append(df[mask].copy())

    df_rel = pd.concat(dfs_filtered, ignore_index=True)
    print(f"Kept {len(df_rel)} contacts involving late-infected individuals.")

    print("\nContacts per month (overall dataset):")
    print(months_counts.sort_index())

    print("\nAnalyzing 14 days prior to infection for late infected individuals...")
    individuals_with_contacts = 0
    total_prior_contacts = 0
    contact_types = {"with_infected": 0, "with_healthy": 0}

    window_sec = 14 * 24 * 3600

    df_rel["src_inf_ts"] = df_rel["src_device_id"].map(infections_dict)
    df_rel["dst_inf_ts"] = df_rel["dst_device_id"].map(infections_dict)

    for _, row in late_infections.iterrows():
        u_id = str(row["anonymous_id"])
        inf_ts = row["ts"]

        mask = (
            ((df_rel["src_device_id"] == u_id) | (df_rel["dst_device_id"] == u_id)) &
            (df_rel["ts"] <= inf_ts) &
            (df_rel["ts"] >= (inf_ts - window_sec))
        )
        user_contacts = df_rel[mask]

        if len(user_contacts) > 0:
            individuals_with_contacts += 1
            total_prior_contacts += len(user_contacts)

            for _, c_row in user_contacts.iterrows():
                other_id = c_row["dst_device_id"] if c_row["src_device_id"] == u_id else c_row["src_device_id"]
                other_inf_ts = infections_dict.get(other_id)

                if other_inf_ts is not None and other_inf_ts <= c_row["ts"]:
                    contact_types["with_infected"] += 1
                else:
                    contact_types["with_healthy"] += 1

    print(f"\nOf {len(late_infections)} late-infected people, {individuals_with_contacts} had ANY contacts recorded in the 14 days prior to their infection.")
    print(f"Total prior contacts for these people: {total_prior_contacts}")
    print(f"Contacts with people who were ALREADY infected at the time: {contact_types['with_infected']}")
    print(f"Contacts with people who were not yet infected or never infected: {contact_types['with_healthy']}")


if __name__ == "__main__":
    main()

# Analyze contacts of users diagnosed in June 2020 or later.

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

    print("Loading contacts (highly optimized)...")
    cols = ["o_s", "contact_duration_sec", "src_device_id", "dst_device_id"]

    dfs_filtered = []
    months_counts_dict = {}

    for f in contact_files():
        print(f"Reading {f.name}...")
        chunk = pd.read_csv(f, usecols=cols, dtype={"contact_duration_sec": "float32", "src_device_id": "str", "dst_device_id": "str"})
        chunk = chunk[chunk["contact_duration_sec"] > 0]

        months = chunk["o_s"].str[:7]
        vc = months.value_counts()
        for m, count in vc.items():
            months_counts_dict[m] = months_counts_dict.get(m, 0) + count

        mask = chunk["src_device_id"].isin(late_ids) | chunk["dst_device_id"].isin(late_ids)
        df_filtered = chunk[mask].copy()

        if len(df_filtered) > 0:
            df_filtered["ts"] = pd.to_datetime(df_filtered["o_s"], utc=True, format="ISO8601", errors="coerce").astype("int64") // 10**9
            df_filtered = df_filtered.dropna(subset=["ts"])
            dfs_filtered.append(df_filtered)

    df_rel = pd.concat(dfs_filtered, ignore_index=True) if dfs_filtered else pd.DataFrame()
    print(f"Kept {len(df_rel)} contacts involving late-infected individuals.")

    print("\nContacts per month (overall dataset):")
    for m in sorted(months_counts_dict.keys()):
        print(f"{m}: {months_counts_dict[m]}")

    print("\nAnalyzing 14 days prior to infection for late infected individuals...")
    individuals_with_contacts = 0
    total_prior_contacts = 0
    contact_types = {"with_infected": 0, "with_healthy": 0}

    window_sec = 14 * 24 * 3600

    if len(df_rel) > 0:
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

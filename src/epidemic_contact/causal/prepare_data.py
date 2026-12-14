"""Validate the diagnosis registry and prepare the shared causal contact cache."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    from epidemic_contact.causal.protocol import (
        CACHE_END,
        CACHE_START,
        CONTACTS_CACHE,
        load_diagnoses,
    )
    from epidemic_contact.config import DATA_DIR, INFECTION_FILE, contact_files
    from epidemic_contact.data.contacts import load_all_contacts

    files = contact_files()
    if not files or not INFECTION_FILE.is_file():
        parser.error(
            f"Found {len(files)} contact archives in {DATA_DIR}. "
            f"Diagnosis archive present: {INFECTION_FILE.is_file()}. "
            "Set SAMOVAR_DATA_DIR to the folder containing part-*_contact_h3_10.zip "
            f"and {INFECTION_FILE.name}."
        )
    if not load_diagnoses():
        parser.error("The diagnosis archive contains no valid dates.")
    contacts = load_all_contacts(CACHE_START, CACHE_END)
    print(f"Ready: {len(contacts):,} contacts in {CONTACTS_CACHE}")


if __name__ == "__main__":
    main()

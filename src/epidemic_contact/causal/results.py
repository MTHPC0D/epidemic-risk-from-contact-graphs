"""Read metrics and metadata from both current and archived experiments."""

import json
from pathlib import Path

# Older runs used French JSON field names. Keep the files on disk intact.
_LEGACY_KEYS = {
    "residu_avant": "residual_before",
    "residu_apres": "residual_after",
    "orthogonalite": "orthogonality",
    "tau_choisi": "selected_tau",
    "nom": "name",
    "valeur": "value",
    "n_evenements_exposition": "n_exposure_events",
    "n_users_actifs": "n_active_users",
    "incidences_totales": "total_incidences",
    "paires_potentielles_sans_cap": "potential_pairs_uncapped",
    "n_users_au_dessus": "n_users_above_cap",
    "pct_users_au_dessus": "pct_users_above_cap",
    "incidences_supprimees": "removed_incidences",
    "pct_incidences_supprimees": "pct_incidences_removed",
    "pct_paires_potentielles_supprimees": "pct_potential_pairs_removed",
    "fenetre_observation": "observation_window",
    "n_paires_uniques": "n_unique_pairs",
    "n_deja_diagnostiques_a_T": "n_diagnosed_by_T",
    "n_eligibles": "n_eligible",
    "seeds_connus_a_T": "known_seeds_at_T",
    "degre": "degree",
    "n_positifs": "n_positives",
    "ratio_desequilibre": "imbalance_ratio",
    "protocole": "protocol",
    "observation_jours": "observation_days",
    "horizons_evalues": "horizons_evaluated",
    "caps_evalues": "caps_evaluated",
    "pct_non_nuls": "pct_nonzero",
    "masse_top_0.1pct": "mass_top_0.1pct",
    "masse_top_1pct": "mass_top_1pct",
    "apres_scaler_pct_abs_z_lt_0.01": "pct_abs_z_lt_0.01_after_scaling",
    "apres_scaler_max_abs_z": "max_abs_z_after_scaling",
    "residu_temoin_aleatoire": "random_control_residual",
    "n_dims_corr_sup_0.1": "n_dims_corr_above_0.1",
    "localisation": "localization",
    "transfert": "transfer",
    "n_alertes": "n_alerts",
    "vrais_positifs": "true_positives",
    "par_fold": "by_fold",
    "erreur": "error",
    "ic95": "ci95",
    "p_positif": "p_positive",
    "densite": "density",
    "adjacence_s": "adjacency_s",
    "disque_mb": "disk_mb",
    "chargement_s": "loading_s",
    "alignement_s": "alignment_s",
    "memoire": "memory",
    "paires": "pairs",
    "materiel": "hardware",
    "entrainement": "training",
    "voisin_diagnostique": "diagnosed_neighbor",
    "exposition_non_nulle": "nonzero_exposure",
    "auc_moy": "mean_auc",
    "ap_moy": "mean_ap",
    "lift_moy": "mean_lift",
    "n_personnes_cappees": "n_users_capped",
    "n_paires_perdues_par_cap": "n_pairs_removed_by_cap",
    "pct_paires_perdues_par_cap": "pct_pairs_removed_by_cap",
}


def _english_keys(record: dict) -> dict:
    for key in list(record):
        if key in _LEGACY_KEYS:
            record.setdefault(_LEGACY_KEYS[key], record.pop(key))
    return record


def read_result(path: Path) -> dict:
    """Normalize nested keys, giving precedence to existing English fields."""
    return json.loads(path.read_text(encoding="utf-8"), object_hook=_english_keys)

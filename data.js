// Généré par generate_data.py. NE PAS ÉDITER À LA MAIN.
window.DATA = {
  "meta": {
    "cours": "Initiation à la programmation",
    "session": "2026",
    "modele": "DKT",
    "auc": 0.79,
    "sessions_entrainement": "2024-2025",
    "quiz_total": 6,
    "quiz_courant": 4,
    "seuil_alerte": 0.4,
    "cohorte_totale": 397,
    "notions": [
      "Variables",
      "Conditions",
      "Boucles",
      "Fonctions",
      "Listes",
      "Récursivité"
    ],
    "nature_donnees": "synthétiques",
    "graine": 20261130,
    "ancrage_cas": 0.4,
    "cas_limites": {
      "E1": [
        "A05"
      ],
      "E2": [
        "A07"
      ],
      "E3": [
        "A08"
      ],
      "E4": [
        "A01",
        "A06"
      ],
      "E5": [
        "A03"
      ],
      "E6": [
        "A02"
      ]
    },
    "groupes": [
      {
        "numero": 1,
        "nom": "bases fragiles",
        "action": "Organiser un atelier de remise à niveau sur les conditions avant le quiz 5"
      },
      {
        "numero": 2,
        "nom": "acquis à consolider",
        "action": "Assigner une série d'exercices ciblés sur les boucles"
      },
      {
        "numero": 3,
        "nom": "en progression",
        "action": "Maintenir le parcours prévu"
      },
      {
        "numero": 4,
        "nom": "autonomes",
        "action": "Proposer des items d'approfondissement sur la récursivité"
      }
    ],
    "items_notions": {
      "Q1-01": "Variables",
      "Q1-02": "Variables",
      "Q1-03": "Variables",
      "Q1-04": "Variables",
      "Q1-05": "Variables",
      "Q1-06": "Variables",
      "Q1-07": "Variables",
      "Q1-08": "Variables",
      "Q1-09": "Variables",
      "Q1-10": "Variables",
      "Q1-11": "Variables",
      "Q1-12": "Variables",
      "Q2-01": "Conditions",
      "Q2-02": "Variables",
      "Q2-03": "Conditions",
      "Q2-04": "Conditions",
      "Q2-05": "Conditions",
      "Q2-06": "Variables",
      "Q2-07": "Conditions",
      "Q2-08": "Conditions",
      "Q2-09": "Variables",
      "Q2-10": "Variables",
      "Q2-11": "Variables",
      "Q2-12": "Conditions",
      "Q3-01": "Boucles",
      "Q3-02": "Boucles",
      "Q3-03": "Variables",
      "Q3-04": "Boucles",
      "Q3-05": "Boucles",
      "Q3-06": "Conditions",
      "Q3-07": "Conditions",
      "Q3-08": "Boucles",
      "Q3-09": "Conditions",
      "Q3-10": "Conditions",
      "Q3-11": "Conditions",
      "Q3-12": "Variables",
      "Q4-01": "Fonctions",
      "Q4-02": "Fonctions",
      "Q4-03": "Conditions",
      "Q4-04": "Fonctions",
      "Q4-05": "Fonctions",
      "Q4-06": "Conditions",
      "Q4-07": "Fonctions",
      "Q4-08": "Boucles",
      "Q4-09": "Conditions",
      "Q4-10": "Fonctions",
      "Q4-11": "Conditions",
      "Q4-12": "Fonctions",
      "Q5-01": "Listes",
      "Q5-02": "Fonctions",
      "Q5-03": "Boucles",
      "Q5-04": "Fonctions",
      "Q5-05": "Boucles",
      "Q5-06": "Boucles",
      "Q5-07": "Boucles",
      "Q5-08": "Boucles",
      "Q5-09": "Listes",
      "Q5-10": "Fonctions",
      "Q5-11": "Fonctions",
      "Q5-12": "Listes"
    }
  },
  "apprenants": [
    {
      "id": "A01",
      "pseudo": "Apprenant 01",
      "p_par_quiz": [
        0.57,
        0.51,
        0.43,
        0.41
      ],
      "p_courante": 0.41,
      "dernier_item": "Q4-10",
      "prochain_item": "Q5-01",
      "jours_inactivite": 11,
      "notions": {
        "Variables": "M",
        "Conditions": "P",
        "Boucles": "N",
        "Fonctions": "N",
        "Listes": "N",
        "Récursivité": "N"
      },
      "motif_modele": "2 items du quiz 4 non validés",
      "action_proposee": "Réactiver les items Q4-02 et Q4-08, échoués",
      "groupe": 1
    },
    {
      "id": "A02",
      "pseudo": "Apprenant 02",
      "p_par_quiz": [
        0.8,
        0.81,
        0.83,
        0.82
      ],
      "p_courante": 0.82,
      "dernier_item": "Q4-04",
      "prochain_item": "Q5-01",
      "jours_inactivite": 11,
      "notions": {
        "Variables": "M",
        "Conditions": "M",
        "Boucles": "M",
        "Fonctions": "M",
        "Listes": "M",
        "Récursivité": "P"
      },
      "motif_modele": "Réussite aux 4 derniers items",
      "action_proposee": "Proposer un item d'approfondissement sur la récursivité",
      "groupe": 4
    },
    {
      "id": "A03",
      "pseudo": "Apprenant 03",
      "p_par_quiz": [
        0.26,
        0.26,
        0.26,
        0.26
      ],
      "p_courante": 0.26,
      "dernier_item": "Q4-05",
      "prochain_item": "Q5-01",
      "jours_inactivite": 13,
      "notions": {
        "Variables": "M",
        "Conditions": "P",
        "Boucles": "N",
        "Fonctions": "N",
        "Listes": "N",
        "Récursivité": "N"
      },
      "motif_modele": "Q4-05 non validé après 3 tentatives",
      "action_proposee": "Remplacer Q5-01 par un item de difficulté inférieure",
      "groupe": 1
    },
    {
      "id": "A04",
      "pseudo": "Apprenant 04",
      "p_par_quiz": [
        0.58,
        0.56,
        0.62,
        0.6
      ],
      "p_courante": 0.6,
      "dernier_item": "Q4-10",
      "prochain_item": "Q5-01",
      "jours_inactivite": 7,
      "notions": {
        "Variables": "M",
        "Conditions": "M",
        "Boucles": "M",
        "Fonctions": "P",
        "Listes": "N",
        "Récursivité": "N"
      },
      "motif_modele": "Réussite aux 5 derniers items",
      "action_proposee": "Proposer un item d'approfondissement sur les fonctions",
      "groupe": 2
    },
    {
      "id": "A05",
      "pseudo": "Apprenant 05",
      "p_par_quiz": [
        0.8,
        0.67,
        0.48,
        0.35
      ],
      "p_courante": 0.35,
      "dernier_item": "Q4-08",
      "prochain_item": "Q5-01",
      "jours_inactivite": 9,
      "notions": {
        "Variables": "M",
        "Conditions": "P",
        "Boucles": "N",
        "Fonctions": "N",
        "Listes": "N",
        "Récursivité": "N"
      },
      "motif_modele": "Échec aux 4 derniers items",
      "action_proposee": "Insérer une série de révision sur les conditions avant le quiz 5",
      "groupe": 1
    },
    {
      "id": "A06",
      "pseudo": "Apprenant 06",
      "p_par_quiz": [
        0.52,
        0.46,
        0.45,
        0.38
      ],
      "p_courante": 0.38,
      "dernier_item": "Q4-04",
      "prochain_item": "Q5-01",
      "jours_inactivite": 8,
      "notions": {
        "Variables": "M",
        "Conditions": "P",
        "Boucles": "N",
        "Fonctions": "N",
        "Listes": "N",
        "Récursivité": "N"
      },
      "motif_modele": "2 items du quiz 4 non validés",
      "action_proposee": "Réactiver les items Q4-01 et Q4-02, échoués",
      "groupe": 1
    },
    {
      "id": "A07",
      "pseudo": "Apprenant 07",
      "p_par_quiz": [
        0.14,
        0.23,
        0.31,
        0.42
      ],
      "p_courante": 0.42,
      "dernier_item": "Q4-08",
      "prochain_item": "Q5-01",
      "jours_inactivite": 7,
      "notions": {
        "Variables": "M",
        "Conditions": "M",
        "Boucles": "P",
        "Fonctions": "N",
        "Listes": "N",
        "Récursivité": "N"
      },
      "motif_modele": "2 items du quiz 4 non validés",
      "action_proposee": "Réactiver les items Q4-06 et Q4-07, échoués",
      "groupe": 3
    },
    {
      "id": "A08",
      "pseudo": "Apprenant 08",
      "p_par_quiz": [
        0.76,
        0.77,
        0.76,
        0.42
      ],
      "p_courante": 0.42,
      "dernier_item": "Q4-08",
      "prochain_item": "Q5-01",
      "jours_inactivite": 0,
      "notions": {
        "Variables": "M",
        "Conditions": "M",
        "Boucles": "P",
        "Fonctions": "P",
        "Listes": "N",
        "Récursivité": "N"
      },
      "motif_modele": "Échec aux 3 derniers items",
      "action_proposee": "Insérer une série de révision sur les boucles avant le quiz 5",
      "groupe": 2
    }
  ]
};

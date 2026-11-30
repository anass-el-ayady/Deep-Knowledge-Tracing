#!/usr/bin/env python3
"""Générateur de données synthétiques pour les maquettes de restitution DKT.

Écrit `data.js` (et non `data.json`) : `window.DATA = {...};`, pour que le site
s'ouvre par double-clic en file:// sans serveur.

Bibliothèque standard uniquement (random, json, argparse). Déterministe :
mêmes paramètres -> fichier identique, octet pour octet.

Invariant : les sorties du « modèle » (trajectoires, notions, items, inactivité)
ne dépendent PAS de --seuil. Le seuil est un paramètre de restitution, inscrit
dans meta.seuil_alerte et lu par la seule maquette B. Les cas limites sont
construits autour de --ancrage (0.40 par défaut) ; le récapitulatif console
vérifie chaque cas par rapport au seuil effectif et signale tout écart.

Usage :
    python3 generate_data.py
    python3 generate_data.py --seuil 0.50 --ancrage 0.50
    python3 generate_data.py --graine 42 --pseudo prenoms
"""

import argparse
import json
import random
import sys

GRAINE_DEFAUT = 20261130
QUIZ_TOTAL = 6
NOTIONS = ["Variables", "Conditions", "Boucles", "Fonctions", "Listes", "Récursivité"]

# Prénoms inventés, sans existence d'état civil connue, explicitement fictifs.
PRENOMS_FICTIFS = [
    "Abélor", "Brivane", "Célyth", "Dorvaël", "Ézilio", "Faunelle",
    "Galdrin", "Hyvène", "Isarre", "Jorvel", "Kelvane", "Lusmire",
]

# Toutes les probabilités sont manipulées en centièmes (entiers) puis
# converties : arrondi exact à deux décimales, bornes [0.05, 0.95].
P_MIN, P_MAX = 5, 95


def borne(c):
    return max(P_MIN, min(P_MAX, int(c)))


def interpole(rng, debut, fin, q, bruit):
    """Trajectoire de `debut` à `fin` sur q points, bruit sur les points intérieurs."""
    vals = []
    for i in range(q):
        base = debut + (fin - debut) * i / (q - 1)
        if 0 < i < q - 1:
            base += rng.randint(-bruit, bruit)
        vals.append(int(round(base)))
    return vals


# --- Profils (construits explicitement, jamais laissés au hasard) -----------

def profil_e1(rng, q, anc):
    """Déclin net, termine sous le seuil."""
    debut = rng.randint(68, 80)
    fin = anc - rng.randint(4, 9)
    return sorted(interpole(rng, debut, fin, q, 2), reverse=True)


def profil_e2(rng, q, anc):
    """Progression régulière, part du plus bas, termine juste au-dessus."""
    debut = anc - rng.randint(24, 28)
    fin = anc + rng.randint(1, 3)
    return sorted(interpole(rng, debut, fin, q, 2))


def profil_e3(rng, q, anc):
    """Plateau élevé puis chute brutale (>= 0,30), termine juste au-dessus."""
    fin = anc + rng.randint(1, 4)
    plateau = rng.randint(74, 82)
    vals = [plateau + rng.randint(-2, 2) for _ in range(q - 1)] + [fin]
    vals[-2] = max(vals[-2], fin + 30)
    return vals


def profil_e4(rng, q, anc):
    """Paire séparée de <= 0,03, de part et d'autre du seuil."""
    k, m = rng.choice([(1, 1), (1, 2), (2, 1)])
    paire = []
    for fin in (anc - k, anc + m):
        debut = rng.randint(45, 60)
        paire.append(interpole(rng, debut, fin, q, 3))
    return paire


def profil_e5(rng, q, anc):
    """Stagnation basse, sous le seuil."""
    niveau = anc - rng.randint(10, 16)
    return [niveau + rng.randint(-2, 2) for _ in range(q)]


def profil_e6(rng, q, anc):
    """Niveau élevé et stable (témoin)."""
    niveau = rng.randint(82, 90)
    return [niveau + rng.randint(-2, 2) for _ in range(q)]


def profil_ordinaire(rng, q, anc):
    """Trajectoire moyenne, nettement au-dessus de l'ancrage."""
    debut = rng.randint(anc + 12, anc + 28)
    fin = rng.randint(anc + 15, anc + 30)
    return interpole(rng, debut, fin, q, 3)


# --- Autres sorties ---------------------------------------------------------

def niveaux_notions(rng, p_c):
    """Niveaux M/P/N cohérents avec p_courante, non croissants dans l'ordre des notions."""
    n = len(NOTIONS)
    n_m = int(round(p_c / 100 * n - 0.8 + rng.uniform(-0.6, 0.6)))
    n_m = max(0, min(n, n_m))
    if p_c >= 60:
        n_m = max(n_m, 2)
    n_p = min(rng.randint(1, 2), n - n_m)
    seq = ["M"] * n_m + ["P"] * n_p + ["N"] * (n - n_m - n_p)
    return {notion: niveau for notion, niveau in zip(NOTIONS, seq)}


# Forme de la notion dans une phrase (« sur les boucles », « sur la récursivité »).
ARTICLES = {
    "Variables": "les variables", "Conditions": "les conditions", "Boucles": "les boucles",
    "Fonctions": "les fonctions", "Listes": "les listes", "Récursivité": "la récursivité",
}

# Type d'action attribué à chaque cas limite, pour que les apprenants signalés
# reçoivent des actions différentes. Les autres suivent leur niveau.
ACTION_PAR_CAS = {
    "E1": "revision", "E2": "reactivation", "E3": "revision",
    "E4": "reactivation", "E5": "remplacement", "E6": "poursuite",
}
REPERE_MOTIF = 50  # sous 0,50 : motif d'échec ; indépendant du seuil d'alerte


def motif_et_action(rng, code, q, p_c, dernier_item, prochain_item, notions):
    """Motif issu de l'historique d'items et action proposée (formulée comme décidée)."""
    num_dernier = int(dernier_item.split("-")[1])
    frontiere = next((n for n in NOTIONS if notions[n] != "M"), None)
    sujet = ARTICLES[frontiere or NOTIONS[-1]]
    echeance = ("avant le quiz %d" % (q + 1)) if q < QUIZ_TOTAL else "avant la fin du cours"

    genre = ACTION_PAR_CAS.get(code) or ("poursuite" if p_c >= REPERE_MOTIF else "revision")
    if genre == "remplacement" and prochain_item == AUCUN_ITEM:
        genre = "revision"

    if genre == "poursuite":
        motif = "Réussite aux %d derniers items" % rng.randint(3, 5)
        action = ("Proposer un item d'approfondissement sur %s" % sujet if frontiere
                  else "Poursuivre le parcours sans modification")
    elif genre == "revision":
        motif = "Échec aux %d derniers items" % rng.randint(3, 4)
        action = "Insérer une série de révision sur %s %s" % (sujet, echeance)
    elif genre == "remplacement":
        motif = "%s non validé après %d tentatives" % (dernier_item, rng.randint(3, 4))
        action = "Remplacer %s par un item de difficulté inférieure" % prochain_item
    else:  # reactivation
        a, b = sorted(rng.sample(range(1, num_dernier), 2))
        items = ["Q%d-%02d" % (q, a), "Q%d-%02d" % (q, b)]
        motif = "%d items du quiz %d non validés" % (2, q)
        action = "Réactiver les items %s et %s, échoués" % tuple(items)
    return motif, action


# --- Correspondance item -> notion (maquette A) --------------------------------

AUCUN_ITEM = "aucun"
ITEMS_PAR_QUIZ = 12


def items_notions(rng, q):
    """Notion associée à chaque item des quiz 1 à q+1. Le quiz k introduit
    NOTIONS[k-1] (item 01) et revient sur les deux notions précédentes."""
    res = {}
    for k in range(1, min(q + 1, QUIZ_TOTAL) + 1):
        pool = NOTIONS[max(0, k - 3):k]
        for j in range(1, ITEMS_PAR_QUIZ + 1):
            res["Q%d-%02d" % (k, j)] = NOTIONS[k - 1] if j == 1 else rng.choice(pool)
    return res


# --- Groupes (maquette E) -----------------------------------------------------

GROUPES = [(1, "bases fragiles"), (2, "acquis à consolider"),
           (3, "en progression"), (4, "autonomes")]


def groupe_de(traj, notions):
    """Groupe par profil de maîtrise (indépendant du seuil)."""
    n_m = sum(1 for v in notions.values() if v == "M")
    if traj[-1] - traj[0] >= 10:
        return 3
    if n_m <= 1:
        return 1
    if n_m >= 4:
        return 4
    return 2


def frontiere(notions):
    return next((n for n in NOTIONS if notions[n] != "M"), NOTIONS[-1])


def bloc_groupes(apprenants, q):
    echeance = ("avant le quiz %d" % (q + 1)) if q < QUIZ_TOTAL else "avant la fin du cours"
    res = []
    for num, nom in GROUPES:
        membres = [a for a in apprenants if a["groupe"] == num]
        if not membres:
            continue
        fronts = [frontiere(a["notions"]) for a in membres]
        sujet = ARTICLES[max(NOTIONS, key=lambda n: (fronts.count(n), -NOTIONS.index(n)))]
        action = {
            1: "Organiser un atelier de remise à niveau sur %s %s" % (sujet, echeance),
            2: "Assigner une série d'exercices ciblés sur %s" % sujet,
            3: "Maintenir le parcours prévu",
            4: "Proposer des items d'approfondissement sur %s" % sujet,
        }[num]
        res.append({"numero": num, "nom": nom, "action": action})
    return res


# --- Vérification des cas limites -------------------------------------------

def verifier(cas, traj_par_id, s):
    """Renvoie {code: (ids, ok, commentaire)} évalué au seuil effectif s (centièmes)."""
    res = {}
    t = traj_par_id
    departs = {i: v[0] for i, v in t.items()}

    (i1,) = cas["E1"]
    v = t[i1]
    ok = all(a >= b for a, b in zip(v, v[1:])) and v[0] - v[-1] >= 15 and v[-1] < s
    res["E1"] = ok

    (i2,) = cas["E2"]
    v = t[i2]
    plus_bas = all(departs[i2] < d for i, d in departs.items() if i != i2)
    ok = all(a <= b for a, b in zip(v, v[1:])) and s <= v[-1] <= s + 4 and plus_bas
    res["E2"] = ok

    (i3,) = cas["E3"]
    v = t[i3]
    chute = max(a - b for a, b in zip(v, v[1:]))
    ok = chute >= 30 and s <= v[-1] <= s + 4
    res["E3"] = ok

    ia, ib = cas["E4"]
    a, b = t[ia][-1], t[ib][-1]
    ok = abs(a - b) <= 3 and (a < s) != (b < s)
    res["E4"] = ok

    (i5,) = cas["E5"]
    v = t[i5]
    ok = v[-1] < s and max(v) - min(v) <= 5
    res["E5"] = ok

    (i6,) = cas["E6"]
    v = t[i6]
    ok = min(v) >= 75 and max(v) - min(v) <= 6
    res["E6"] = ok

    return res


ROLES = {
    "E1": "déclin net, sous le seuil",
    "E2": "progression, part du plus bas, juste au-dessus",
    "E3": "chute brutale >= 0,30, juste au-dessus",
    "E4": "paire <= 0,03 de part et d'autre du seuil",
    "E5": "stagnation basse, sous le seuil",
    "E6": "élevé et stable (témoin)",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=8, help="nombre d'apprenants (>= 7)")
    ap.add_argument("--quiz", type=int, default=4, help="quiz courant (2 à 6)")
    ap.add_argument("--seuil", type=float, default=0.40, help="seuil d'alerte (maquette B uniquement)")
    ap.add_argument("--ancrage", type=float, default=0.40,
                    help="valeur autour de laquelle les cas limites sont construits")
    ap.add_argument("--graine", type=int, default=GRAINE_DEFAUT)
    ap.add_argument("--pseudo", choices=["numeros", "prenoms"], default="numeros")
    ap.add_argument("--sortie", default="data.js")
    args = ap.parse_args()

    if args.n < 7:
        sys.exit("--n doit valoir au moins 7 : les cas E1 à E6 mobilisent 7 apprenants.")
    if not 2 <= args.quiz <= QUIZ_TOTAL:
        sys.exit("--quiz doit être compris entre 2 et %d." % QUIZ_TOTAL)

    q = args.quiz
    anc = int(round(args.ancrage * 100))
    s = int(round(args.seuil * 100))
    rng = random.Random(args.graine)

    # 1. Trajectoires, dans un ordre fixe de consommation du générateur.
    profils = [("E1", profil_e1(rng, q, anc)),
               ("E2", profil_e2(rng, q, anc)),
               ("E3", profil_e3(rng, q, anc))]
    paire = profil_e4(rng, q, anc)
    profils += [("E4", paire[0]), ("E4", paire[1]),
                ("E5", profil_e5(rng, q, anc)),
                ("E6", profil_e6(rng, q, anc))]
    profils += [(None, profil_ordinaire(rng, q, anc)) for _ in range(args.n - 7)]
    profils = [(code, [borne(c) for c in traj]) for code, traj in profils]

    # 2. Attribution aléatoire (mais déterministe) des identifiants :
    #    l'ordre alphabétique ne trahit pas les cas.
    numeros = list(range(1, args.n + 1))
    rng.shuffle(numeros)

    # 3. Pseudonymes : générateur séparé, pour que le choix de --pseudo
    #    ne modifie aucun chiffre.
    if args.pseudo == "prenoms":
        noms = random.Random(args.graine + 1).sample(
            PRENOMS_FICTIFS, min(args.n, len(PRENOMS_FICTIFS)))
        noms += ["Fictif %02d" % i for i in range(len(noms) + 1, args.n + 1)]
    else:
        noms = ["Apprenant %02d" % i for i in range(1, args.n + 1)]

    # Générateur séparé pour motifs et actions : leur ajout ne modifie aucun chiffre.
    rng_actions = random.Random(args.graine + 2)

    apprenants = []
    cas = {code: [] for code in ROLES}
    traj_par_id = {}
    for (code, traj), num in zip(profils, numeros):
        ident = "A%02d" % num
        traj_par_id[ident] = traj
        if code:
            cas[code].append(ident)
        dernier = "Q%d-%02d" % (q, rng.randint(4, 12))
        prochain = ("Q%d-01" % (q + 1)) if q < QUIZ_TOTAL else AUCUN_ITEM
        inactivite = rng.randint(0, 14)
        notions = niveaux_notions(rng, traj[-1])
        motif, action = motif_et_action(rng_actions, code, q, traj[-1], dernier, prochain, notions)
        apprenants.append({
            "id": ident,
            "pseudo": noms[num - 1],
            "p_par_quiz": [c / 100 for c in traj],
            "p_courante": traj[-1] / 100,
            "dernier_item": dernier,
            "prochain_item": prochain,
            "jours_inactivite": inactivite,
            "notions": notions,
            "motif_modele": motif,
            "action_proposee": action,
            "groupe": groupe_de(traj, notions),
        })
    apprenants.sort(key=lambda a: a["id"])
    for code in cas:
        cas[code].sort()

    data = {
        "meta": {
            "cours": "Initiation à la programmation",
            "session": "2026",
            "modele": "DKT",
            "auc": 0.79,
            "sessions_entrainement": "2024-2025",
            "quiz_total": QUIZ_TOTAL,
            "quiz_courant": q,
            "seuil_alerte": round(args.seuil, 2),
            "cohorte_totale": 397,
            "notions": NOTIONS,
            "nature_donnees": "synthétiques",
            "graine": args.graine,
            "ancrage_cas": round(args.ancrage, 2),
            "cas_limites": cas,
            "groupes": bloc_groupes(apprenants, q),
            # Générateur séparé : cet ajout ne modifie aucun chiffre existant.
            "items_notions": items_notions(random.Random(args.graine + 4), q),
        },
        "apprenants": apprenants,
    }

    corps = json.dumps(data, ensure_ascii=False, indent=2)
    with open(args.sortie, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Généré par generate_data.py. NE PAS ÉDITER À LA MAIN.\n")
        f.write("window.DATA = " + corps + ";\n")

    # 4. Récapitulatif console.
    verif = verifier(cas, traj_par_id, s)
    pseudo = {a["id"]: a["pseudo"] for a in apprenants}
    fmt = lambda v: " ".join("%.2f" % (c / 100) for c in v)
    print("data.js écrit : %s  (graine %d, n=%d, quiz %d/%d, seuil %.2f, ancrage %.2f)"
          % (args.sortie, args.graine, args.n, q, QUIZ_TOTAL, args.seuil, args.ancrage))
    print()
    print("Cas  Apprenant           Trajectoire                  État  Rôle")
    tout_ok = True
    for code in ROLES:
        for ident in cas[code]:
            etat = "ok" if verif[code] else "ÉCHEC"
            tout_ok &= verif[code]
            serie = fmt(traj_par_id[ident])
            print("%-4s %-19s %-28s %-5s %s"
                  % (code, "%s (%s)" % (ident, pseudo[ident]), serie, etat, ROLES[code]))
    signales = sorted(i for i, v in traj_par_id.items() if v[-1] < s)
    print()
    print("Signalés par la maquette B (p_courante < %.2f) : %s"
          % (args.seuil, ", ".join(signales) or "aucun"))
    for a in apprenants:
        if a["id"] in signales:
            print("  %s  %-38s -> %s" % (a["id"], a["motif_modele"], a["action_proposee"]))
    if not tout_ok:
        print()
        print("ATTENTION : au moins un cas limite n'est pas satisfait au seuil %.2f."
              % args.seuil)
        if s != anc:
            print("Les cas sont construits autour de l'ancrage %.2f. Pour les conserver,"
                  " régénérer avec --ancrage %.2f." % (args.ancrage, args.seuil))
        else:
            sys.exit(1)  # seuil = ancrage : un échec est une erreur du générateur


if __name__ == "__main__":
    main()

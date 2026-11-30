# Maquettes de restitution d'une prédiction DKT

Instrument de recherche (thèse en SIC) : six restitutions des **mêmes** sorties
d'un modèle DKT, sur la même cohorte fictive, au même instant du cours.
Site statique : HTML + CSS + JS, sans dépendance, sans build, sans réseau.

## Régénérer les données

```sh
python3 generate_data.py                # défauts : --n 8 --quiz 4 --seuil 0.40 --graine 20261130
```

Le script écrit `data.js` (ne pas l'éditer à la main) et affiche quel apprenant
remplit quel cas limite (E1 à E6). Toujours vérifier ce récapitulatif avant une réunion.

- Le générateur est déterministe : mêmes paramètres, fichier identique.
- `--seuil` ne modifie **que** `meta.seuil_alerte`, donc la seule maquette B
  (et la variante « statut » de E). Les sorties du modèle n'en dépendent pas.
- Les cas limites sont construits autour de `--ancrage` (0.40 par défaut).
  Pour changer le seuil **et** conserver les cas : `--seuil 0.50 --ancrage 0.50`
  (toutes les valeurs changent alors).
- Champs affichés par une seule maquette mais présents pour tous :
  `motif_modele`, `action_proposee` (B), `groupe` (E) ; dans `meta` : `groupes` (E)
  et `items_notions`, la notion associée à chaque item (A).
  Leur ajout ne modifie aucun chiffre existant.
- `--pseudo prenoms` remplace « Apprenant 01… » par des prénoms inventés,
  sans modifier aucun chiffre.

## Ouvrir

Double-cliquer sur `index.html`. Aucun serveur requis, fonctionne hors ligne.

## Conduire un walkthrough

- `presentation.html?ordre=BCDA` : une maquette par écran, dans l'ordre donné
  (défaut `ABCDE` ; la vue apprenant L s'ajoute à la demande : `?ordre=ABCDEL`).
  Lettres : A–D, E groupes, L vue apprenant.
- `presentation.html?maquette=C` : une maquette seule.
- Maquette L (vue apprenant) : `?maquette=L&variante=probabilite|statut|notions`
  (apprenant E1 par défaut, ou `&apprenant=A03`).
- Clavier : `→` / `←` pour naviguer, `Échap` pour revenir à l'accueil.
- Passer le navigateur en plein écran (F11) : la barre d'adresse affiche
  l'ordre et ne doit pas être visible du participant.
- Consigner l'ordre utilisé dans le protocole d'entretien.
- Version papier : imprimer `presentation.html?ordre=…` (une maquette par page,
  A4 paysage ; activer « graphiques d'arrière-plan » si le navigateur le demande).

`analyse.html` est la grille d'analyse du chercheur : ne jamais l'ouvrir devant
un participant.

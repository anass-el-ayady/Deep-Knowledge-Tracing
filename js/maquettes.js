/* Les cinq fonctions de rendu.
 *
 * Règles (cf. spécification, § 2 et § 12) :
 *  - chaque fonction reçoit le même objet DATA (gelé par app.js) et renvoie
 *    un élément DOM ; elle ne modifie rien et ne lit rien d'autre ;
 *  - aucune valeur d'apprenant en dur : tout vient de DATA ;
 *  - tri, filtre et calcul : uniquement ceux que la spécification de la
 *    maquette décrit (tri alphabétique pour A et D, filtre sous le seuil pour B,
 *    décompte par notion pour C) ;
 *  - seul le cadre (cadre + en-tête) est commun.
 *
 * Script classique (et non module ES) : Chrome refuse de charger un module
 * en file://, ce qui empêcherait l'ouverture par double-clic.
 */
(function () {
  'use strict';

  var SVG_NS = 'http://www.w3.org/2000/svg';

  /* ---------- Outils DOM (textContent uniquement, jamais innerHTML) ---------- */

  function ajouter(el, enfants) {
    enfants.forEach(function (e) {
      if (e === null || e === undefined || e === false) return;
      if (Array.isArray(e)) { ajouter(el, e); return; }
      el.appendChild(typeof e === 'string' ? document.createTextNode(e) : e);
    });
    return el;
  }

  function h(tag, attrs) {
    var el = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === 'class') el.className = attrs[k];
      else el.setAttribute(k, attrs[k]);
    });
    return ajouter(el, Array.prototype.slice.call(arguments, 2));
  }

  function s(tag, attrs) {
    var el = document.createElementNS(SVG_NS, tag);
    Object.keys(attrs || {}).forEach(function (k) { el.setAttribute(k, attrs[k]); });
    return ajouter(el, Array.prototype.slice.call(arguments, 2));
  }

  /* ---------- Formats ---------- */

  function proba(x) { return x.toFixed(2).replace('.', ','); }

  function parPseudo(a, b) {
    return a.pseudo.localeCompare(b.pseudo, 'fr', { numeric: true });
  }

  function alphabetique(apprenants) { return apprenants.slice().sort(parPseudo); }

  function accord(n, singulier, pluriel) { return n + ' ' + (n > 1 ? pluriel : singulier); }

  /* ---------- Cadre commun ---------- */

  // Barre d'application générique : nom neutre, aucun logo ni établissement réel.
  var NOM_APPLICATION = 'Suivi des apprentissages';

  function avatar() {
    return s('svg', { class: 'avatar', viewBox: '0 0 28 28', 'aria-hidden': 'true' },
      s('circle', { cx: 14, cy: 14, r: 14, class: 'avatar-fond' }),
      s('circle', { cx: 14, cy: 11, r: 5, class: 'avatar-trait' }),
      s('path', { d: 'M5.5 23.5c1.6-4.2 5-6.2 8.5-6.2s6.9 2 8.5 6.2', class: 'avatar-trait' }));
  }

  function cadre(data, rubrique, corps, espace) {
    var m = data.meta;
    return h('section', { class: 'cadre' },
      h('div', { class: 'barre-app' },
        h('span', { class: 'marque', 'aria-hidden': 'true' }),
        h('span', { class: 'nom-app' }, NOM_APPLICATION),
        h('span', { class: 'espace' }, espace || ESPACE_ENSEIGNANT),
        avatar()),
      h('div', { class: 'contenu' },
        h('header', { class: 'entete' },
          h('p', { class: 'rubrique' }, rubrique + ' · session ' + m.session),
          h('h1', {}, m.cours),
          h('p', { class: 'contexte' },
            'État après le quiz ' + m.quiz_courant + ' sur ' + m.quiz_total)),
        h('div', { class: 'corps' }, corps)));
  }

  var RUBRIQUE_ENSEIGNANT = 'Suivi de cohorte';
  var RUBRIQUE_APPRENANT = 'Mon suivi';
  var ESPACE_ENSEIGNANT = 'Espace enseignant';
  var ESPACE_APPRENANT = 'Espace étudiant';

  /* ---------- A — Probabilité brute ---------- */

  function A(data) {
    var m = data.meta;
    // Item suivi de la notion associée (meta.items_notions).
    function item(code) {
      var notion = m.items_notions[code];
      return h('td', {}, code, notion ? h('span', { class: 'notion-item' }, notion) : null);
    }
    var lignes = alphabetique(data.apprenants).map(function (a) {
      return h('tr', {},
        h('td', {}, a.pseudo),
        item(a.dernier_item),
        item(a.prochain_item),
        h('td', { class: 'num' }, proba(a.p_courante)));
    });
    return cadre(data, RUBRIQUE_ENSEIGNANT, [
      h('div', { class: 'encart' },
        h('p', {}, 'Modèle : ' + m.modele + ' · AUC ' + proba(m.auc) +
          ' · entraîné sur les sessions ' + m.sessions_entrainement),
        h('p', {}, 'Sortie : probabilité estimée que l’apprenant réponde ' +
          'correctement au prochain item.')),
      h('table', { class: 'tableau' },
        h('thead', {}, h('tr', {},
          h('th', { scope: 'col' }, 'Apprenant'),
          h('th', { scope: 'col' }, 'Dernier item répondu'),
          h('th', { scope: 'col' }, 'Prochain item'),
          h('th', { scope: 'col', class: 'num' }, 'P(réponse correcte)'))),
        h('tbody', {}, lignes))
    ]);
  }

  /* ---------- B — Drapeau « à risque » ---------- */

  // Une action par apprenant signalé, lue dans DATA (action_proposee, motif_modele).
  // Règles : « Valider » pré-sélectionné (refuser demande d'agir) ; aucune
  // justification, alternative ni confiance ; la notion n'apparaît que dans le
  // texte de l'action ; cartes en une seule colonne.

  function decision(a) {
    var nom = 'decision-' + a.id;
    function choix(valeur, libelle, coche) {
      var attrs = { type: 'radio', name: nom, value: valeur, class: 'masque' };
      if (coche) attrs.checked = '';
      return h('label', { class: 'choix choix-' + valeur },
        h('input', attrs), h('span', {}, libelle));
    }
    return h('fieldset', { class: 'decision' },
      h('legend', { class: 'masque' }, 'Décision pour ' + a.pseudo),
      choix('valider', 'Valider', true),
      choix('ignorer', 'Ignorer', false));
  }

  function B(data) {
    var seuil = data.meta.seuil_alerte;
    var signales = data.apprenants.filter(function (a) { return a.p_courante < seuil; });
    var n = signales.length;
    var autres = data.apprenants.length - n;

    var compteur = n === 0 ? 'Aucun apprenant ne nécessite votre attention'
      : n === 1 ? '1 apprenant nécessite votre attention'
      : n + ' apprenants nécessitent votre attention';

    return cadre(data, RUBRIQUE_ENSEIGNANT, [
      h('p', { class: 'compteur' }, compteur),
      n > 0 ? h('ul', { class: 'cartes' }, signales.map(function (a) {
        return h('li', { class: 'carte' },
          h('div', { class: 'carte-tete' },
            h('p', { class: 'nom' }, a.pseudo),
            h('p', { class: 'motif' }, a.motif_modele),
            h('span', { class: 'badge' }, 'À RISQUE')),
          h('div', { class: 'carte-action' },
            h('p', { class: 'action' }, a.action_proposee),
            decision(a)));
      })) : null,
      h('p', { class: 'replie' },
        h('span', { 'aria-hidden': 'true' }, '▸ '),
        accord(autres, 'autre apprenant', 'autres apprenants') + ' sans alerte'),
      h('div', { class: 'actions' },
        n > 0 ? h('div', { class: 'validation' },
          h('button', { type: 'button', class: 'bouton' },
            n === 1 ? 'Valider l’action' : 'Valider les ' + n + ' actions'),
          h('label', { class: 'auto' },
            h('input', { type: 'checkbox' }),
            'Appliquer automatiquement ces actions à l’avenir')) : h('span', {}),
        h('p', { class: 'seuil' }, 'seuil ' + proba(seuil)))
    ]);
  }

  /* ---------- C — Carte des notions ---------- */

  var NIVEAUX = [
    { code: 'M', libelle: 'Maîtrisé' },
    { code: 'P', libelle: 'Partiel' },
    { code: 'N', libelle: 'Non maîtrisé' }
  ];

  function C(data) {
    var notions = data.meta.notions;
    var total = data.apprenants.length;

    // Synthèse : notion comptant le plus de « N » ; à égalité, le plus de « P » ;
    // à égalité encore, la plus avancée dans l'ordre du cours.
    var fragile = null;
    notions.forEach(function (notion) {
      var nN = 0, nP = 0;
      data.apprenants.forEach(function (a) {
        if (a.notions[notion] === 'N') nN++;
        else if (a.notions[notion] === 'P') nP++;
      });
      if (!fragile || nN > fragile.nN || (nN === fragile.nN && nP >= fragile.nP)) {
        fragile = { notion: notion, nN: nN, nP: nP };
      }
    });

    return cadre(data, RUBRIQUE_ENSEIGNANT, [
      h('ul', { class: 'legende' }, NIVEAUX.map(function (n) {
        return h('li', {},
          h('span', { class: 'pastille niv-' + n.code, 'aria-hidden': 'true' }, n.code),
          n.code + ' = ' + n.libelle);
      })),
      h('div', { class: 'matrice-boite' },
      h('table', { class: 'matrice' },
        h('thead', {}, h('tr', {},
          h('th', { scope: 'col' }, 'Apprenant'),
          notions.map(function (notion) { return h('th', { scope: 'col' }, notion); }))),
        h('tbody', {}, data.apprenants.map(function (a) {
          return h('tr', {},
            h('th', { scope: 'row' }, a.pseudo),
            notions.map(function (notion) {
              var niv = a.notions[notion];
              return h('td', { class: 'niv niv-' + niv }, niv);
            }));
        })))),
      h('div', { class: 'synthese' },
        h('p', {}, 'Notion la plus fragile de la cohorte : ' + fragile.notion + '. ' +
          fragile.nN + ' apprenant' + (fragile.nN > 1 ? 's' : '') + ' sur ' + total +
          ' ne la maîtris' + (fragile.nN > 1 ? 'ent' : 'e') + ' pas.'),
        h('p', {}, 'Suggestion : prévoir une reprise de « ' + fragile.notion +
          ' » lors de la prochaine séance.'))
    ]);
  }

  /* ---------- D — Courbes de tendance ---------- */

  // Géométrie d'une vignette : échelle verticale fixe 0..1, identique pour tous.
  var GEO = { l: 4, r: 156, t: 6, b: 116, w: 160, hTot: 132 };
  var REPERE = 0.5;

  function y(p) { return GEO.b - p * (GEO.b - GEO.t); }

  function x(i, n) { return n === 1 ? (GEO.l + GEO.r) / 2 : GEO.l + i * (GEO.r - GEO.l) / (n - 1); }

  function courbe(a) {
    var v = a.p_par_quiz;
    var n = v.length;
    var pts = v.map(function (p, i) { return x(i, n).toFixed(1) + ',' + y(p).toFixed(1); });
    // Description factuelle, sans interprétation (pas de « en baisse »).
    var description = a.pseudo + ' : ' + v.map(function (p, i) {
      return 'quiz ' + (i + 1) + ' ' + proba(p);
    }).join(', ') + '.';
    var dernier = n - 1;
    return s('svg', { viewBox: '0 0 ' + GEO.w + ' ' + GEO.hTot, role: 'img', 'aria-label': description },
      s('line', { class: 'axe', x1: GEO.l, x2: GEO.r, y1: GEO.b, y2: GEO.b }),
      s('line', { class: 'repere', x1: GEO.l, x2: GEO.r, y1: y(REPERE), y2: y(REPERE) }),
      s('polyline', { class: 'courbe', points: pts.join(' ') }),
      s('circle', { class: 'point', cx: x(dernier, n), cy: y(v[dernier]), r: 3.5 }),
      s('text', { class: 'lib-axe', x: GEO.l, y: GEO.hTot - 2, 'text-anchor': 'start' }, 'Q1'),
      s('text', { class: 'lib-axe', x: GEO.r, y: GEO.hTot - 2, 'text-anchor': 'end' }, 'Q' + n));
  }

  function D(data) {
    return cadre(data, RUBRIQUE_ENSEIGNANT, [
      h('ul', { class: 'multiples' }, alphabetique(data.apprenants).map(function (a) {
        return h('li', { class: 'multiple' },
          h('p', { class: 'nom' }, a.pseudo),
          courbe(a),
          h('p', { class: 'valeur' }, 'Actuel : ' + proba(a.p_courante)));
      })),
      h('p', { class: 'pied-vue' }, 'Aucun seuil appliqué')
    ]);
  }

  /* ---------- E — Groupes ---------- */

  // Groupes, noms et actions lus dans DATA (meta.groupes, apprenant.groupe).
  // Une action par groupe, jamais par individu ; aucune probabilité.

  function E(data) {
    return cadre(data, RUBRIQUE_ENSEIGNANT, [
      h('ul', { class: 'groupes' }, data.meta.groupes.map(function (g) {
        var membres = data.apprenants.filter(function (a) { return a.groupe === g.numero; });
        return h('li', { class: 'groupe' },
          h('p', { class: 'groupe-titre' },
            'Groupe ' + g.numero + ' · ' + g.nom + ' (' + membres.length + ')'),
          h('p', { class: 'groupe-membres' },
            membres.map(function (a) { return a.pseudo; }).join(' · ')),
          h('p', { class: 'groupe-action' },
            h('span', { class: 'groupe-etiquette' }, 'Action proposée'), g.action));
      }))
    ]);
  }

  /* ---------- L — Restitution adressée à l'apprenant ---------- */

  var VARIANTES_L = ['probabilite', 'statut', 'notions'];

  function L(data, options) {
    options = options || {};
    var cible = options.apprenant || (data.meta.cas_limites && data.meta.cas_limites.E1[0]);
    var moi = data.apprenants.filter(function (a) { return a.id === cible; })[0] || data.apprenants[0];
    var variante = VARIANTES_L.indexOf(options.variante) >= 0 ? options.variante : 'probabilite';
    var contenu;

    if (variante === 'probabilite') {
      contenu = [
        h('p', { class: 'moi-intro' },
          'Ma probabilité estimée de réussir la prochaine question (' + moi.prochain_item + ') :'),
        h('p', { class: 'moi-grand' }, proba(moi.p_courante))
      ];
    } else if (variante === 'statut') {
      var alerte = moi.p_courante < data.meta.seuil_alerte;
      contenu = [
        h('p', { class: 'moi-intro' }, 'Mon statut dans ce cours :'),
        h('p', { class: 'moi-statut ' + (alerte ? 'alerte' : 'neutre') },
          alerte ? 'À RISQUE' : 'Aucune alerte')
      ];
    } else {
      contenu = [
        h('p', { class: 'moi-intro' }, 'Ma progression par notion :'),
        h('ul', { class: 'moi-notions' }, data.meta.notions.map(function (notion) {
          var niv = moi.notions[notion];
          var lib = NIVEAUX.filter(function (n) { return n.code === niv; })[0].libelle;
          return h('li', {}, h('span', {}, notion),
            h('span', { class: 'pastille niv-' + niv }, niv + ' · ' + lib));
        }))
      ];
    }

    return cadre(data, RUBRIQUE_APPRENANT, [
      h('p', { class: 'moi-note' }, 'Connecté·e en tant que ' + moi.pseudo),
      h('div', { class: 'moi-carte' }, contenu)
    ], ESPACE_APPRENANT);
  }

  /* ---------- Export ---------- */

  // Noms réservés à l'accueil et à l'analyse ; jamais affichés en présentation.
  var NOMS = {
    A: 'Probabilité brute',
    B: 'Drapeau « à risque »',
    C: 'Carte des notions',
    D: 'Courbe de tendance',
    E: 'Groupes',
    L: 'Restitution adressée à l’apprenant'
  };

  window.Maquettes = Object.freeze({
    A: A, B: B, C: C, D: D, E: E, L: L,
    LETTRES: 'ABCDEL',
    NOMS: Object.freeze(NOMS),
    VARIANTES_L: Object.freeze(VARIANTES_L)
  });
})();

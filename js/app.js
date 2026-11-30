/* Chargement, routage, mode présentation.
 *
 * L'invariant est garanti ici : window.DATA (data.js, généré par Python) est lu
 * une seule fois, gelé en profondeur, puis passé tel quel à chaque maquette.
 * Aucune maquette ne peut le modifier ni en recevoir une variante.
 */
(function () {
  'use strict';

  var BANDEAU = 'Données fictives · maquette de recherche';
  var ORDRE_DEFAUT = 'ABCDE';  // L (vue apprenant) exclue du walkthrough enseignant par défaut

  function geler(o) {
    Object.keys(o).forEach(function (k) {
      if (o[k] !== null && typeof o[k] === 'object') geler(o[k]);
    });
    return Object.freeze(o);
  }

  var DATA = window.DATA ? geler(window.DATA) : null;
  var M = window.Maquettes;

  function el(tag, cls, texte) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (texte) e.textContent = texte;
    return e;
  }

  function bandeau() { return el('p', 'bandeau', BANDEAU); }

  function erreurDonnees(cible) {
    var box = el('div', 'erreur');
    box.appendChild(el('p', '', 'Données introuvables : le fichier data.js est absent ou invalide.'));
    box.appendChild(el('p', '', 'Le régénérer avec : python3 generate_data.py'));
    cible.appendChild(box);
  }

  function parametres() {
    var p = {};
    location.search.replace(/^\?/, '').split('&').forEach(function (kv) {
      if (!kv) return;
      var i = kv.indexOf('=');
      var k = decodeURIComponent(i < 0 ? kv : kv.slice(0, i));
      p[k] = i < 0 ? '' : decodeURIComponent(kv.slice(i + 1).replace(/\+/g, ' '));
    });
    return p;
  }

  /* ---------- Accueil ---------- */

  function accueil() {
    var cible = document.getElementById('vignettes');
    if (!DATA) { erreurDonnees(cible); return; }

    M.LETTRES.split('').forEach(function (lettre) {
      var li = el('li', 'vignette');
      var a = document.createElement('a');
      a.href = 'presentation.html?maquette=' + lettre;

      var mini = el('div', 'miniature');
      mini.setAttribute('aria-hidden', 'true');
      mini.setAttribute('inert', '');
      mini.appendChild(M[lettre](DATA));
      a.appendChild(mini);
      a.appendChild(el('span', 'legende-vignette', lettre + ' · ' + M.NOMS[lettre]));
      if (lettre === 'L') {
        a.appendChild(el('span', 'note-vignette', ''));
      }
      li.appendChild(a);

      if (lettre === 'L') {
        var v = el('p', 'variantes', 'Variantes : ');
        M.VARIANTES_L.forEach(function (nom, i) {
          if (i) v.appendChild(document.createTextNode(' · '));
          var lien = document.createElement('a');
          lien.href = 'presentation.html?maquette=L&variante=' + nom;
          lien.textContent = nom;
          v.appendChild(lien);
        });
        li.appendChild(v);
      }
      document.getElementById('vignettes').appendChild(li);
    });

    var g = document.getElementById('graine');
    if (g) g.textContent = DATA.meta.graine;
  }

  /* ---------- Présentation ---------- */

  function sequence(p) {
    var brut = (p.maquette || p.ordre || ORDRE_DEFAUT).toUpperCase();
    var vues = [];
    brut.split('').forEach(function (c) {
      if (M.LETTRES.indexOf(c) >= 0 && vues.indexOf(c) < 0) vues.push(c);
    });
    if (p.maquette) vues = vues.slice(0, 1);
    if (!vues.length) {
      console.warn('Paramètre invalide (' + brut + ') : ordre par défaut ' + ORDRE_DEFAUT);
      vues = ORDRE_DEFAUT.split('');
    }
    return vues;
  }

  function presentation() {
    var scene = document.getElementById('scene');
    if (!DATA) { erreurDonnees(scene); return; }

    var p = parametres();
    var options = { variante: p.variante, apprenant: p.apprenant };
    // Toutes les vues sont rendues d'emblée (nécessaire à l'impression) ;
    // aucun attribut, titre ni numéro ne permet d'en déduire l'étiquette.
    var ecrans = sequence(p).map(function (lettre) {
      var ecran = el('div', 'ecran');
      ecran.appendChild(M[lettre](DATA, options));
      ecran.appendChild(bandeau());
      ecran.hidden = true;
      scene.appendChild(ecran);
      return ecran;
    });

    var courant = 0;
    function afficher(i) {
      courant = Math.max(0, Math.min(ecrans.length - 1, i));
      ecrans.forEach(function (e, j) { e.hidden = j !== courant; });
      ajuster();
    }

    // Mise à l'échelle pour occuper l'écran (projecteur, portable).
    function ajuster() {
      var e = ecrans[courant];
      var k = Math.min(window.innerWidth / 880, window.innerHeight / 690);
      k = Math.max(0.4, Math.min(1.6, k));
      e.style.transform = 'scale(' + k.toFixed(3) + ')';
    }

    document.addEventListener('keydown', function (ev) {
      if (ev.key === 'ArrowRight') { afficher(courant + 1); ev.preventDefault(); }
      else if (ev.key === 'ArrowLeft') { afficher(courant - 1); ev.preventDefault(); }
      else if (ev.key === 'Escape') { location.href = 'index.html'; }
    });
    window.addEventListener('resize', ajuster);
    afficher(0);
  }

  var page = document.body.getAttribute('data-page');
  if (page === 'accueil') accueil();
  else if (page === 'presentation') presentation();
})();

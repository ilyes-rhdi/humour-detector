# Expression faciale — DataScience Club

Une petite démo de vision par ordinateur réalisée par le **DataScience Club**. Elle classe les expressions faciales visibles depuis la caméra ou une image importée.

Cette application est une adaptation de [Emoji Face Detector](https://github.com/LuizAlencar17/emoji-face-detector) par LuizAlencar17. Son dépôt indique une licence MIT et conserve l’attribution du projet d’origine.

## Démarrer

Ouvre la page publiée sur GitHub Pages, ou lance localement depuis ce dossier :

    python -m http.server 8765 --bind 127.0.0.1

Puis visite http://127.0.0.1:8765 et autorise la caméra. La caméra fonctionne sur localhost ou HTTPS. La bibliothèque face-api.js est chargée depuis jsDelivr, une connexion Internet est donc nécessaire.

## Approche data science

1. **Acquisition** — image caméra ou photo choisie par l’utilisateur.
2. **Détection** — TinyFaceDetector localise les visages avec un seuil réglable.
3. **Classification** — FaceExpressionNet fournit des scores pour sept catégories d’expressions.
4. **Suivi temporel** — association des visages entre images et lissage EMA réglable pour réduire les variations.
5. **Analyse et export** — affichage de la distribution moyenne, du temps d’inférence et de la cadence; export JSON des scores bruts et lissés, des réglages et des boîtes de détection.

## Vie privée et limites

La vidéo est traitée dans le navigateur et n’est pas envoyée à un serveur par l’application. Aucune image n’est enregistrée automatiquement. La capture et l’export se déclenchent uniquement quand l’utilisateur clique sur les boutons correspondants. Les fichiers de la caméra restent dans la session locale.

Les scores classent des expressions faciales visibles; ils ne mesurent pas l’humeur ou l’état intérieur. Ils ne sont pas calibrés ni évalués ici sur un jeu de test représentatif. La lumière, l’angle, la caméra et les données d’entraînement peuvent influer sur les prédictions. Démo éducative uniquement, pas pour prendre des décisions importantes concernant une personne.

## Crédits

- Application d’origine : [LuizAlencar17/emoji-face-detector](https://github.com/LuizAlencar17/emoji-face-detector)
- Inférence faciale : [face-api.js](https://github.com/justadudewhohacks/face-api.js)
- Adaptation et interface : **DataScience Club**

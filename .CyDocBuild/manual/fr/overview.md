---
id: overview
title: CyNLMM
description: Locomotion par learned motion matching, indépendante du moteur.
section: Guides
order: 0
sourceRevision: 1
next: quickstart
---

## Rôle de CyNLMM {#purpose}

CyNLMM 0.1.0 est une bibliothèque C++20 de locomotion temps réel par Learned Motion Matching. Elle utilise CyNNL 0.4.0 pour l'inférence et l'entraînement des réseaux. Le runtime CPU ne demande pas Vulkan ; le runtime de foule optionnel enregistre ses calculs dans le command buffer Vulkan de l'application hôte.

Un bake hors ligne transforme une banque de mouvements en asset `.cynlmm`. Trois réseaux remplacent la banque résidente et la recherche du plus proche voisin au runtime :

| Réseau | Entrée → sortie | Rôle |
| --- | --- | --- |
| Projector | 27 → 59 floats | Transformer une requête de mouvement en état. |
| Stepper | 59 → 59 floats | Prédire le delta d'état normalisé du tick suivant. |
| Decompressor | 59 → 128 floats | Décoder l'état en pose, vitesse du root et contacts des pieds. |

L'état réunit 27 features de matching et un latent de dimension 32. Le Compressor sert uniquement à l'entraînement et n'est pas inclus dans l'asset runtime.

```diagram
{"type":"flow","title":"De la banque de mouvements au runtime","description":"Effectuer le bake une fois, puis utiliser le même asset entraîné dans une session CPU ou Vulkan.","nodes":[{"id":"bank","label":"Banque de mouvements","x":0,"y":0},{"id":"bake","label":"Bake hors ligne","x":220,"y":0},{"id":"asset","label":"Asset .cynlmm","x":440,"y":0},{"id":"runtime","label":"Session CPU ou Vulkan","x":660,"y":0}],"edges":[{"from":"bank","to":"bake"},{"from":"bake","to":"asset"},{"from":"asset","to":"runtime"}]}
```

## Choisir un parcours {#workflows}

- [Compiler et créer un premier asset](doc:quickstart).
- [Importer des clips BVH et choisir l'entraînement](doc:baking).
- [Animer les personnages de gameplay sur CPU](doc:cpu-runtime).
- [Piloter une foule sur le device Vulkan de l'hôte](doc:gpu-runtime).
- [Comprendre les coordonnées, features et le format d'asset](doc:data-format).
- [Comparer les performances et exporter un scénario](doc:performance).
- [Résoudre les problèmes d'intégration courants](doc:troubleshooting).

La session CPU comprend l'inertialisation et le verrouillage des pieds par IK deux os. Le chemin GPU utilise une inertialisation exponentielle en espace pose et ne fournit pas le solveur de verrouillage des pieds du CPU.

## Distribution et références {#references}

Il s'agit de la distribution des sources 0.1.0. Compiler la bibliothèque et les outils en ligne de commande pour votre hôte ; aucune application graphique ni paquet binaire précompilé n'est fourni ici. CyNLMM utilise la [licence MIT](https://github.com/MrMybal/CyNLMM/blob/main/LICENSE). Conserver les licences de CyNNL et des autres composants utilisés dans votre compilation.

L'algorithme s'appuie sur Holden, Kanoun, Perepichka et Popa, *Learned Motion Matching*, SIGGRAPH 2020. Les sources, notes de version et le suivi des problèmes se trouvent dans le [dépôt CyNLMM](https://github.com/MrMybal/CyNLMM). Les performances correspondent à un jeu de données procédural et à une configuration de mesure précis ; elles ne garantissent pas les résultats d'autres banques ou matériels.

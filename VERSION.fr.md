# CyNLMM 0.1.0

[English](VERSION.md) · [README](README.fr.md)

Statut : **distribution des sources**. Ce texte décrit l'instantané des sources, sans lui attribuer un statut Alpha, Beta ou Stable. Aucun paquet binaire précompilé n'accompagne cette publication.

## Contenu

- Runtime CPU C++20 avec squelette de 21 os, locomotion fixe à 60 Hz, contrôleur à ressorts, inertialisation et verrouillage des pieds par IK deux os.
- Runtime de foule Vulkan optionnel sur le device hôte, avec buffers de pose et matrices monde.
- Bake CPU et étapes d'entraînement supervisé GPU optionnelles, animation procédurale, import BVH et presets tiny/balanced.
- Assets `.cynlmm` version 1 avec normalisations, réseaux runtime et validation CRC32.
- Intégration CMake, outils de bake/benchmark et tests CPU/Vulkan.
- README anglais/français et manuel hors ligne généré avec la **bibliothèque CyDoc 0.2.0**. CyNLMM reste en version 0.1.0.

## Limites et suivi des problèmes

- CyNNL 0.4.0 est une dépendance séparée obligatoire. Vulkan et Slang sont facultatifs pour le CPU seul.
- Le bake GPU conserve l'autoencodeur et les rollouts BPTT sur CPU. Le runtime GPU ne comprend pas le verrouillage des pieds CPU.
- Le squelette neutre comporte 21 os ; vérifier la qualité du reciblage sur vos BVH.
- La première compilation GPU des pipelines peut être lente ; un cache persistant réduit le travail de démarrage répété.
- Les benchmarks d'exemple dépendent du jeu de données, du preset, du driver et du matériel. Ils ne promettent pas ces performances sur toutes les plateformes.
- Le workflow CPU GitHub existant demande la variable de dépôt `CYNNL_REPO` et l'accès à cette dépendance ; les étapes de compilation dépendent de la présence de son checkout. Une compilation sautée ne valide pas la bibliothèque.
- Cet instantané n'a pas de liste séparée de bugs confirmés. Consulter le [suivi des problèmes](https://github.com/MrMybal/CyNLMM/issues) ; cela ne signifie pas une absence de bugs.

Voir le [manuel](Documentation/Documentation.html#/fr/overview) pour l'intégration. Télécharger l'archive complète des sources ou cloner le dépôt pour ouvrir le lecteur localement ; la vue de fichiers GitHub n'exécute pas son HTML.

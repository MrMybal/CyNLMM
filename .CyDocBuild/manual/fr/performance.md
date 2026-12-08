---
id: performance
title: Performances et exports de scénario
description: Interpréter les mesures d'exemple et les reproduire avec cynlmm-bench.
section: Référence
parent: overview
order: 6
sourceRevision: 1
previous: data-format
next: troubleshooting
---

## Périmètre des mesures {#scope}

Les mesures d'exemple enregistrées utilisent la banque procédurale, Windows 10, une RTX 3090, un GPU intégré AMD Radeon(TM) Graphics, un CPU à 24 threads et MSVC 17.10 en Release. Le scénario et le preset influencent qualité et durée. Ces chiffres sont des mesures de référence, pas des objectifs universels de performance.

```sh
cynlmm-bench --help
cynlmm-bench --quick --asset locomotion.cynlmm
cynlmm-bench --asset locomotion.cynlmm --device NVIDIA --agents 1000 --agents 10000 --csv results.csv --export-obj scenario.obj --export-csv scenario.csv
```

`--device` et `--agents` sont répétables. Par défaut, la compilation Vulkan mesure les devices NVIDIA, AMD et Intel disponibles. `--quick` sélectionne le parcours court. Comparer à intervalle de recherche égal et distinguer une recherche seule d'un tick d'animation complet.

## Mémoire et reconstruction {#memory}

| Asset | Bake enregistré | Reconstruction | Après Projector | Taille d'asset | Motion matching classique | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `tiny` | CPU 36 s / GPU 32 s | 0.46° / 0.65 cm | 3.2° / 3.1 cm | 152.8 Kio | 4 236 Kio | ×27.7 |
| `balanced` | GPU 467 s | 0.16° / 0.23 cm | 1.9° / 2.2 cm | 525.1 Kio | 6 695 Kio | ×12.8 |

Le matching classique compte la banque brute, les features et la structure AABB du KNN. La banque tiny contient 6 059 frames (101 s), pour 3 491 + 745 Kio ; balanced contient 9 576 frames (160 s), pour 5 517 + 1 177 Kio. Les réseaux de taille fixe peuvent économiser davantage de mémoire lorsque la banque croît. Le bake GPU comprend toujours l'autoencodeur et les rollouts CPU.

## Latence CPU {#cpu}

Latence de recherche mono-thread, en microsecondes par requête :

| Méthode | tiny | balanced |
| --- | --- | --- |
| KNN exact avec AABB | 8.6 | 13.7 |
| KNN force brute | 47.7 | 79.6 |
| Projector | 5.0 | 23.5 |
| Projector + Decompressor | 11.8 | 53.2 |

Ticks complets de `CpuLmmSession`, intervalle de recherche 10, 24 threads CPU :

| Personnages | tiny µs/tick | tiny µs/personnage | balanced µs/tick | balanced µs/personnage |
| --- | --- | --- | --- | --- |
| 1 | 15 | 15 | 52 | 52 |
| 16 | 190–200 | 12 | 400 | 25 |
| 64 | 270–290 | 4.3–4.6 | 700 | 11 |

Le tick complet comprend inférence, contrôleur, transition, cinématique directe et verrouillage des pieds. La colonne de recherche KNN du benchmark comprend seulement la recherche, sans lecture de pose, transitions ni IK. Le gain principal de cet exemple est la réduction de mémoire à latence comparable, pas une accélération dans toutes les configurations.

## Latence des foules GPU {#gpu}

Les ticks enregistrés de `VkLmmSession` comprennent cinématique directe et matrices monde, avec un intervalle de recherche de 10 et l'inférence CoopMat :

| Device | Agents | tiny ms GPU/tick | tiny ms mur | balanced ms GPU/tick | VRAM |
| --- | --- | --- | --- | --- | --- |
| RTX 3090 | 1 000 | 0.37 | 0.45 | 0.96 | 3.6 Mio |
| RTX 3090 | 10 000 | 0.55 | 0.65 | 1.16 | 36.5 Mio |
| AMD Radeon(TM) Graphics | 1 000 | 3.1 | 3.2 | 4.5 | 3.6 Mio |
| AMD Radeon(TM) Graphics | 10 000 | 28.8 | 29 | 43.1 | 36.5 Mio |

Le temps GPU vient des timestamps entre ticks d'un même command buffer. Le temps mur inclut soumission synchrone et attente. La comparaison CPU/GPU enregistrée après 120 ticks donnait un écart de root inférieur à 0.1 cm et un écart moyen de rotation des os inférieur à 0.015°, avec la configuration CPU de parité. La première compilation des pipelines est exclue des durées en régime établi ; [mettre les pipelines en cache](doc:gpu-runtime#parity) réduit le travail de démarrage répété.

## Exports de scénario {#exports}

`--export-obj` exporte le scénario marche → demi-tour → course → arrêt en polylignes de squelette, toutes les six frames. `--export-csv` enregistre position du root, yaw, vitesse, hauteur des hanches, contacts et verrouillage des pieds à chaque tick. `--csv` écrit les mesures au format `section,name,value,unit`. Ouvrir l'OBJ dans un outil 3D compatible et les CSV dans votre outil d'analyse ; ces exports ne sont pas un renderer de personnage intégré.

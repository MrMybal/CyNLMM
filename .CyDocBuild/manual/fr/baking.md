---
id: baking
title: Créer un asset depuis une banque
description: Importer des animations BVH, choisir un preset et entraîner les réseaux runtime.
section: Guides
parent: overview
order: 2
sourceRevision: 1
previous: quickstart
next: cpu-runtime
---

## Banque procédurale ou BVH {#input}

Sans `--bvh`, `cynlmm-bake` utilise sa banque procédurale de locomotion à 21 os : marche, jog, course, virages, déplacements latéraux, arrêts et segment aléatoire. Les clips BVH importés sont ajoutés à cette banque, sauf si `--no-procedural` est fourni.

```sh
cynlmm-bake --preset tiny --backend cpu --bvh walk.bvh --bvh run.bvh --bvh-scale 0.01 --out mocap.cynlmm
cynlmm-bake --preset balanced --backend auto --bvh walk.bvh --no-procedural --out locomotion.cynlmm
```

Utiliser `--bvh-scale` pour convertir les unités sources en mètres (défaut 0.01) et `--bvh-zup` pour une entrée Z-up. Le reciblage associe les alias d'os courants, dont les préfixes `mixamorig:`, au squelette neutre. Les articulations intermédiaires sont repliées dans l'enfant mappé. Examiner le résultat sur vos clips ; la correspondance des noms ne suffit pas à établir la qualité de l'animation.

## Options de ligne de commande {#options}

| Option | Signification |
| --- | --- |
| `--preset tiny\|balanced` | Taille des réseaux et budget d'entraînement ; défaut `balanced`. |
| `--backend auto\|gpu\|cpu` | Backend des étapes supervisées ; défaut `auto`. |
| `--device name` | Filtre partiel sur le nom du device Vulkan. |
| `--bvh file` | Fichier BVH ; répéter pour plusieurs clips. |
| `--bvh-scale value` | Conversion des unités sources en mètres. |
| `--bvh-zup` | Convertir une entrée Z-up. |
| `--no-procedural` | N'utiliser que les BVH importés ; nécessite au moins un clip. |
| `--seed value` | Graine d'entraînement ; défaut 1234. |
| `--threads count` | Nombre de threads CPU ; 0 signifie tous. |
| `--out file` | Asset produit ; défaut `locomotion.cynlmm`. |
| `--quiet` | Masquer la progression de l'entraînement. |
| `--help` | Afficher l'aide et la version. |

Une demande explicite `gpu` nécessite la compilation Vulkan et un device compatible. `auto` choisit un GPU s'il est disponible. Cela ne déplace pas toutes les étapes d'entraînement sur GPU.

## Étapes d'entraînement {#training}

Le bake utilise des activations SiLU, Adam, des poids EMA et un learning rate décroissant. `BakeConfig::fromPreset` fournit la configuration du preset ; ses champs publics permettent aux appelants C++ d'ajuster les itérations, formes de réseaux et poids de pertes.

1. Entraîner conjointement Compressor et Decompressor comme autoencodeur, avec pertes de pose, vitesse, régularisation du latent et lissage temporel. Intégrer la normalisation du latent dans le Decompressor, puis effectuer un affinage supervisé.
2. Pré-entraîner le Stepper sur les deltas à un pas, puis entraîner les rollouts BPTT avec états initiaux bruités et états issus de l'avance libre.
3. Entraîner le Projector sur des correspondances KNN exactes à partir de requêtes exactes, bruitées et de trajectoires mélangées.
4. Évaluer la reconstruction, la dérive des rollouts et la mémoire, puis enregistrer les réseaux runtime et normalisations.

Le bake GPU accélère l'affinage supervisé du Decompressor, le pré-entraînement du Stepper et le Projector via CyNNL. L'autoencodeur et les rollouts BPTT restent sur CPU car ils nécessitent les gradients d'entrée. Ces étapes peuvent dominer la durée totale de `balanced`.

| Preset | Formes des réseaux runtime | Paramètres runtime | Taille d'asset indicative |
| --- | --- | --- | --- |
| `tiny` | Tous les réseaux 64 × 2 couches cachées | 37 942 | Environ 153 Kio |
| `balanced` | Decompressor/Projector 128 × 3, Stepper 128 × 2 | 133 238 | Environ 525 Kio |

Ces tailles concernent la banque d'exemple fournie. Utiliser la taille sérialisée et les évaluations réelles de votre asset. Livrer le fichier `.cynlmm` avec votre application ; le Compressor d'entraînement et la banque de mouvements ne sont pas nécessaires aux sessions runtime.

## Points d'entrée C++ {#api}

Inclure `cynlmm/bake/baker.hpp` et lier `cynlmm::bake`. `bake(database, config, source)` reçoit une `MocapDatabase` préparée ; `bakeProcedural(config)` crée la banque intégrée. Les deux renvoient `Result<BakeOutput>`. Vérifier `ok()` avant `value()`, puis utiliser `saveAsset(output.asset, path)` et vérifier le `Status` renvoyé.

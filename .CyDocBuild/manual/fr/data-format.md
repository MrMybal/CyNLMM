---
id: data-format
title: Coordonnées et format d'asset
description: Comprendre le squelette, les vecteurs, les sections binaires et la validation.
section: Référence
parent: overview
order: 5
sourceRevision: 1
previous: gpu-runtime
next: performance
---

## Coordonnées et squelette {#coordinates}

Utiliser mètres et secondes, un repère main droite, +Y vers le haut, +Z vers l'avant et +X vers la gauche du personnage. Convertir les centimètres ou coordonnées Z-up à la frontière de l'hôte. Les quaternions décrivent des rotations actives et sont stockés `(w, x, y, z)`. La simulation tourne à 60 Hz.

Le squelette neutre comporte 21 os. L'os 0 est le root de simulation au sol, en yaw seul ; l'os 1 est Hips. Les os 2–4 sont Spine, Spine1 et Head. Les os 5–12 sont les Shoulder, Arm, ForeArm et Hand gauche/droit ; les os 13–20 sont les UpLeg, Leg, Foot et Toe gauche/droit.

## Features, état et pose {#vectors}

Les 27 features de matching sont exprimées dans le repère du root courant et normalisées par groupe :

| Plage | Contenu | Poids de matching |
| --- | --- | --- |
| `[0,6)` | Positions des pieds gauche/droit | 0.75 |
| `[6,12)` | Vitesses des pieds | 1.0 |
| `[12,15)` | Vitesse des hanches | 1.0 |
| `[15,21)` | Positions x/z futures du root à +12, +24 et +36 frames | 1.0 |
| `[21,27)` | Directions x/z futures aux mêmes frames | 1.5 |

L'état de mouvement normalisé contient 59 floats : 27 features et 32 valeurs latentes. La pose décodée contient 128 floats :

| Plage | Contenu |
| --- | --- |
| `[0,120)` | Rotations locales des os 1–20, représentation continue 6D à deux colonnes et reconstruction par Gram–Schmidt. |
| `[120,123)` | Position locale des hanches. |
| `[123,126)` | Vitesse x/z du root et vitesse angulaire autour de +Y. |
| `[126,128)` | Probabilités de contact des pieds gauche/droit. |

Ce vecteur d'entraînement/sortie diffère du `GpuAgentPose` de 96 floats, qui contient des quaternions décodés. Ne pas intervertir leurs strides.

## Conteneur binaire {#container}

`.cynlmm` est little-endian, au format version 1. Les sections sont alignées sur 64 octets. L'en-tête de 64 octets contient le magic `CYNLMM\0\n` dans un champ de huit octets, la version, les flags, le nombre de sections, la taille d'en-tête, la taille totale, les CRC32 du payload et de l'en-tête, puis des octets réservés. La table commence à l'offset 64, avec 32 octets par entrée : tag, flags, offset/taille 64 bits, CRC32 et champ réservé.

| Section | Contenu |
| --- | --- |
| `SKEL` | Noms d'os, parents et offsets de repos. |
| `FEAT` | Constantes de disposition, fréquence et poids de matching. |
| `NORM` | Normalisations des features, latent, pose et delta. |
| `NDEC` | Réseau CyNNL Decompressor avec poids EMA. |
| `NSTP` | Réseau Stepper. |
| `NPRJ` | Réseau Projector. |
| `INFO` | Informations et métriques du bake en lignes UTF-8 `key=value`. |

Les CRC32 protègent l'en-tête, le payload et les sections contre une corruption accidentelle ; ils ne sont pas une signature d'authenticité. `loadAsset` vérifie le format et la taille (256 Mio maximum), les sommes de contrôle, les dimensions des réseaux et la cohérence des normalisations. Traiter `ChecksumMismatch`, `InvalidFormat` et les autres statuts dans l'hôte.

## API publique de sérialisation {#api}

Inclure `cynlmm/core/asset.hpp`. `loadAsset(path)` et `deserializeAsset(bytes)` renvoient `Result<LmmAsset>`. `saveAsset(asset, path)` renvoie un `Status` et écrit un fichier temporaire avant renommage. `serializeAsset(asset)` renvoie un résultat contenant un vecteur d'octets. Appeler `LmmAsset::validate()` pour un asset construit ou modifié en mémoire.

Le champ INFO `source` peut enregistrer les noms des BVH d'entrée. Choisir des noms de démonstration portables pour les assets distribués.

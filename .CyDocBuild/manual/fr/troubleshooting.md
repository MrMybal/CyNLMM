---
id: troubleshooting
title: Résolution des problèmes
description: Résoudre les dépendances manquantes, assets invalides, erreurs de repère et lenteurs GPU.
section: Guides
parent: overview
order: 7
sourceRevision: 1
previous: performance
next:
---

## CMake ne trouve pas CyNNL {#dependency}

Vérifier que `CYNNL_DIR` désigne la racine des sources intactes de CyNNL 0.4.0 et contient `include/cynnl/core/executor.hpp`. Avec `CYNLMM_USE_INSTALLED_CYNNL=ON`, fournir plutôt le paquet installé via `CMAKE_PREFIX_PATH`. Pour Vulkan, la dépendance doit exposer `cynnl::core` et `cynnl::vk`.

Si le schéma des presets est refusé, utiliser CMake 3.25+ ou la [commande de configuration explicite](doc:quickstart#build). Si le compilateur n'est pas détecté sous Windows, utiliser un terminal développeur x64. Pour travailler sans outils GPU, définir `CYNLMM_ENABLE_VULKAN=OFF`.

## L'asset ne se charge pas {#asset}

Vérifier le `Result` et présenter son message de statut à l'utilisateur. Confirmer que le fichier est un asset `.cynlmm` de format version 1, pas un réseau `.cynnl`. Un échec de checksum indique des octets endommagés ou incohérents : recopier ou recréer l'asset plutôt que contourner la validation. Le chargement doit aussi valider la forme des réseaux et les normalisations.

## Le personnage se déplace dans le mauvais sens ou à la mauvaise échelle {#coordinates}

Vérifier les mètres, +Y vers le haut, +Z vers l'avant, l'ordre des quaternions `(w,x,y,z)` et les transformations monde/local de l'hôte. `DesiredMotion` utilise une vitesse planaire monde. L'import BVH dispose de `--bvh-scale` et `--bvh-zup` ; appliquer la conversion une fois, sans la répéter sur un mouvement déjà converti. Suivre la [référence de coordonnées](doc:data-format#coordinates).

Si la vitesse dépend du rendu, utiliser `update(dt)` sur CPU ou accumuler des ticks fixes à 60 Hz sur Vulkan. Lire la pose après actualisation. Garder des identifiants valides et ne pas utiliser de spans périmés après une nouvelle actualisation.

## Le démarrage GPU est lent ou indisponible {#gpu}

La première création des pipelines peut être bien plus lente que l'animation en régime établi. Réutiliser un `VkPipelineCache` persistant et comparer les créations suivantes. Vérifier les capacités réelles du device et le backend choisi plutôt que la seule version Vulkan annoncée. Examiner les statuts de création et d'enregistrement. Une compilation CPU seule ne peut pas satisfaire `--backend gpu`.

Pour les différences de pose, aligner le mode de parité CPU et l'émulation FP16 sur le GPU. Le mode CPU normal comprend verrouillage des pieds et transitions différents ; le comparer directement ne constitue pas un test de parité GPU.

## Aide complémentaire {#help}

Consulter les [notes de version](https://github.com/MrMybal/CyNLMM/blob/main/VERSION.fr.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNLMM/issues). Indiquer les versions CyNLMM/CyNNL, les options de compilation utiles, le backend, un petit échantillon de mouvement reproductible et l'erreur renvoyée. Utiliser des données de démonstration et des noms de fichiers portables pour partager un exemple.

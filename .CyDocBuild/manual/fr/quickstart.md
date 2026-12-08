---
id: quickstart
title: Compilation et premier asset
description: Compiler les outils CPU et créer un asset de locomotion procédurale.
section: Guides
parent: overview
order: 1
sourceRevision: 1
previous: overview
next: baking
---

## Prérequis {#requirements}

Utiliser un compilateur C++20 et CMake 3.23+ pour les commandes de configuration explicites. Les presets CMake fournis, au format version 6, demandent CMake 3.25+. Les indications de compilation existantes ciblent MSVC 17.10+, GCC 12+ ou Clang 16+. Obtenir CyNNL 0.4.0 et le garder intact, normalement dans un checkout voisin `../CyNNL`. Vulkan et Slang sont facultatifs pour une compilation CPU seule.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNLMM.git
cd CyNLMM
```

Choisir une révision de CyNNL dont la version de projet est 0.4.0 ; sa branche courante peut évoluer indépendamment. Pour un autre emplacement, ajouter `-DCYNNL_DIR=/chemin/vers/CyNNL` à la configuration.

## Compiler les outils CPU {#build}

Exécuter ces commandes dans un terminal configuré pour le compilateur. Ninja doit être disponible pour ces presets ; sous Windows, utiliser le terminal développeur x64 de Visual Studio.

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

Les exécutables sont placés dans `build/cpu-release/`. L'équivalent explicite, sans presets, est :

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNLMM_ENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Pour Vulkan, utiliser `vk-release`, avec un SDK Vulkan 1.3+ et `slangc` accessibles à la détection des outils de CyNNL. Les autres presets de compilation sont `cpu-debug` et `vk-debug` ; les presets de test sont fournis pour les configurations release.

## Créer et examiner l'asset {#first-asset}

```sh
./build/cpu-release/cynlmm-bake --preset tiny --backend cpu --out locomotion.cynlmm
./build/cpu-release/cynlmm-bench --quick --asset locomotion.cynlmm
```

Sous Windows, les noms d'exécutables se terminent par `.exe`. La première commande entraîne les réseaux sur la banque procédurale fournie et écrit un asset. Elle affiche sa taille, le ratio mémoire, les erreurs de reconstruction et la durée du bake. La seconde effectue le benchmark court sur cet asset. Elle n'ouvre pas de vue graphique. Ensuite, [charger l'asset dans une session CPU](doc:cpu-runtime#create).

## Intégration CMake {#cmake}

Les cibles publiques sont `cynlmm::core`, `cynlmm::bake` et, si activée, `cynlmm::vk`. Ajouter CyNLMM comme sous-répertoire et lier uniquement les cibles utiles à votre application :

```cmake
set(CYNLMM_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNLMM)
target_link_libraries(my_app PRIVATE cynlmm::core)
```

`CYNNL_DIR` désigne un arbre de sources. L'option `CYNLMM_USE_INSTALLED_CYNNL=ON` utilise plutôt `find_package(CyNNL 0.4 CONFIG)`. Les règles d'installation et d'export de CyNLMM ne sont générées qu'avec des cibles CyNNL importées depuis une installation, pour éviter d'exporter des cibles appartenant à une compilation voisine depuis les sources.

| Option | Défaut | Effet |
| --- | --- | --- |
| `CYNLMM_ENABLE_VULKAN` | ON | Runtime Vulkan et étapes de bake GPU. |
| `CYNLMM_EMBED_SPIRV` | ON | Embarquer les binaires des kernels ; sinon fournir une `SpirvLibrary`. |
| `CYNLMM_BUILD_TOOLS` | Projet principal | Construire `cynlmm-bake`. |
| `CYNLMM_BUILD_TESTS` | Projet principal | Construire les tests CPU et les tests Vulkan optionnels. |
| `CYNLMM_BUILD_BENCHMARKS` | Projet principal | Construire `cynlmm-bench`. |
| `CYNLMM_WARNINGS_AS_ERRORS` | OFF | Traiter les avertissements comme des erreurs. |
| `CYNLMM_INSTALL` | Projet principal | Activer les règles d'installation et d'export applicables. |
| `CYNLMM_USE_INSTALLED_CYNNL` | OFF | Utiliser un paquet CyNNL installé. |

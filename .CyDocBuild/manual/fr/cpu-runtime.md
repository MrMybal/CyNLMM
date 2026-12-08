---
id: cpu-runtime
title: Runtime CPU
description: Charger un asset, animer les personnages et lire les poses pour le gameplay ou le skinning.
section: Runtime
parent: overview
order: 3
sourceRevision: 1
previous: baking
next: gpu-runtime
---

## Créer une session {#create}

Inclure `cynlmm/core/cpu_session.hpp` et lier `cynlmm::core`. La fonction suivante crée un personnage et le fait avancer une fois. Dans une application, conserver l'asset, la session et l'identifiant, puis fournir le mouvement souhaité et actualiser la session à chaque frame.

```cpp
#include "cynlmm/core/cpu_session.hpp"
#include <memory>
#include <utility>

cynlmm::Status firstTick(const char* filename) {
    auto loaded = cynlmm::loadAsset(filename);
    if (!loaded.ok()) return loaded.status();
    auto asset = std::make_shared<const cynlmm::LmmAsset>(std::move(loaded.value()));
    auto created = cynlmm::CpuLmmSession::create(asset);
    if (!created.ok()) return created.status();
    auto session = std::move(created.value());
    auto added = session.addCharacter({0, 0, 0}, 0.0f);
    if (!added.ok()) return added.status();
    const auto id = added.value();
    auto status = session.setDesiredMotion(id, {{0, 0, 1}, 0.0f});
    if (!status.ok()) return status;
    return session.update(1.0f / 60.0f);
}
```

`CpuSessionDesc` prévoit par défaut 64 personnages et une recherche Projector toutes les 10 frames. Les recherches sont décalées entre personnages. Un changement brutal d'entrée peut forcer une recherche lorsque `forceSearchOnInputChange` est actif. Vérifier chaque `Status` ou `Result` avant d'utiliser sa sortie.

## Actualiser et lire les poses {#poses}

`setDesiredMotion(id, motion)` reçoit une vitesse planaire dans le monde et un yaw souhaité ; cette entrée persiste. `update(dt)` accumule le temps et effectue des ticks fixes à 60 Hz, en conservant le reste. `tick()` avance exactement d'un tick.

Chaque tick effectue Stepper, contrôleur à ressorts, recherches Projector prévues, Decompressor, inertialisation, root motion, cinématique directe et verrouillage des pieds. `pose(id)` renvoie une `CharacterPoseView` avec transformations locales/monde, contacts, indicateurs de verrouillage et vitesse du root. Ses spans désignent la mémoire de la session ; les consommer ou les copier avant de modifier ou détruire la session.

`writeWorldMatrices(id, out3x4)` écrit 21 matrices monde 3×4 en row-major : prévoir `kBoneCount * 12` floats. Appliquer les conventions de skinning et transformations inverses de pose de référence de votre moteur ; ces matrices ne constituent pas un renderer complet.

## Contrôles publics {#controls}

| API / réglage | Rôle |
| --- | --- |
| `resetCharacter(id, position, yaw)` | Téléporter et réinitialiser à l'arrêt. |
| `requestSearch(id)` | Demander une recherche Projector au prochain tick. |
| `setTrajectoryOverride(id, optionalQuery)` | Remplacer la trajectoire prédite par une requête dans le repère du root ; annuler avec `std::nullopt`. |
| `RootMode::AnimationDriven` | Utiliser le root motion de l'animation. |
| `RootMode::SimulationAdjusted` | Rapprocher le root motion de la simulation à ressorts ; défaut. |
| `state(id)` / `rawPose(id)` | Examiner l'état normalisé et la sortie brute du Decompressor. |
| `simulation(id)` / `stats()` | Examiner le contrôleur et les compteurs de ticks/recherches. |

Les identifiants valides viennent de `addCharacter` ; ne pas passer d'identifiants arbitraires aux accesseurs de pose ou d'état. `maxCharacters` fixe la capacité à la création.

## Services hôte et parité {#host}

L'inférence par lots et le traitement des personnages utilisent `cynnl::parallelFor`. Installer un `IParallelExecutor` hôte avec `cynnl::setParallelExecutor`, ou utiliser le pool de CyNNL. `cynnl::setHostAllocator` fournit l'intégration de l'allocation. Une session n'est pas thread-safe ; des sessions distinctes peuvent tourner sur des threads différents avec la synchronisation hôte appropriée.

`gpuParityMode=true` sélectionne l'arithmétique GPU : inertialisation exponentielle en espace pose, sans verrouillage des pieds ni recherches forcées. L'associer à `CpuPrecisionMode::Fp16Emulated` pour les [comparaisons GPU](doc:gpu-runtime#parity) ; ce n'est pas le mode CPU normal de gameplay.

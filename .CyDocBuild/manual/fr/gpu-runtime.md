---
id: gpu-runtime
title: Runtime de foule Vulkan
description: Enregistrer l'animation de foule sur le device hôte et utiliser ses buffers de pose.
section: Runtime
parent: cpu-runtime
order: 4
sourceRevision: 1
previous: cpu-runtime
next: data-format
---

## Vulkan fourni par l'hôte {#setup}

Inclure `cynlmm/vk/vk_session.hpp` et lier `cynlmm::vk`. Compiler avec `CYNLMM_ENABLE_VULKAN=ON`, un SDK Vulkan et Slang. CyNLMM ne crée pas le device de l'application. Encapsuler le device hôte avec `VkContext::create(ExternalVkContext{...})` de CyNNL et garder contexte, device, queue et command pool vivants pendant leur utilisation.

La signature principale de création est :

```cpp
static Result<VkLmmSession> create(
    const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
    std::shared_ptr<const LmmAsset> asset, const VkSessionDesc& desc = {});
```

La création transfère les poids des réseaux de façon synchrone. Vérifier le résultat, puis appeler `addAgent(position, yaw)` pour chaque agent et conserver les identifiants renvoyés. `VkSessionDesc::maxAgents` vaut 10 000 par défaut. Utiliser les identifiants valides pour `setDesiredMotion` et vérifier son statut.

## Enregistrer une frame {#recording}

`recordTick(cmd)` enregistre un tick fixe à 60 Hz dans le command buffer fourni. L'hôte gère l'enregistrement, la soumission, la synchronisation et la durée de vie des ressources. Accumuler le temps des frames dans l'hôte et enregistrer le nombre de ticks nécessaire ; ne pas faire dépendre la vitesse d'animation de la fréquence de rendu.

La séquence est Stepper → `lmm_integrate` → Projector planifié → Decompressor → `lmm_finalize`. La finalisation traite les transitions, l'inertialisation exponentielle en espace pose, le décodage des rotations 6D, le root motion, la cinématique directe et les matrices monde optionnelles. Le GPU n'exécute pas le solveur CPU de verrouillage des pieds.

Les données hôte en attente, dont le mouvement souhaité et les nouveaux agents, sont écrites par `vkCmdUpdateBuffer` au tick suivant. Les setters hôte peuvent être utilisés pendant que des ticks précédents sont en vol, mais la session elle-même n'est pas thread-safe. Ne pas enregistrer ou modifier simultanément une session depuis plusieurs threads hôte.

## Buffers de sortie {#buffers}

| Accesseur | Disposition / rôle |
| --- | --- |
| `posesBuffer()` | Un `GpuAgentPose` par agent : 96 floats comprenant root, hanches, contacts, vitesses et 21 quaternions locaux. |
| `worldMatricesBuffer()` | `[agentCount][21][12]` floats, matrices monde 3×4 row-major si activées. |
| `deviceBytes()` | Mémoire device attribuée à la session. |
| `inferBackend()` | Backend d'inférence CyNNL sélectionné. |

Utiliser le buffer de matrices dans le pipeline de skinning hôte. `recordTick` termine par une barrière de visibilité compute/transfer/host ; ajouter la synchronisation appropriée à vos étapes de rendu et transferts entre queues. `recordReadback` copie les poses dans une tranche `TRANSFER_DST`. Les helpers synchrones `tick`, `readPoses`, `readWorldMatrices` et `readStates` servent aux outils et diagnostics ; attendre un readback GPU à chaque frame compromet un parcours de rendu asynchrone.

## Backend, démarrage et parité {#parity}

CyNNL choisit parmi ses chemins CoopMat, CoopVec et FP16 disponibles. Les capacités du device et du driver déterminent le backend utilisable ; la seule version Vulkan ne suffit pas. Fournir un `VkPipelineCache` persistant via `VkSessionDesc::pipelineCache` ou le contexte externe pour réutiliser les compilations. La compilation initiale des réseaux CoopMat `balanced` a pris 130–160 secondes dans la configuration mesurée ; les créations suivantes prenaient moins d'une seconde.

Pour une comparaison numérique, créer une session CPU avec `gpuParityMode=true` et `CpuPrecisionMode::Fp16Emulated`, en alignant ses réglages sur le GPU. Le mode CPU normal comprend des transitions et un verrouillage des pieds différents. Voir les [performances](doc:performance#gpu) pour le périmètre de la comparaison enregistrée.

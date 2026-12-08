<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/CyNLMM">Dépôt</a><br>
      <a href="https://github.com/MrMybal/CyNLMM/issues">Problèmes</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNLMM</strong><br>
      <sub>Cy Neural Learned Motion Matching</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>Distribution des sources</strong></p>
      <p><a href="https://github.com/MrMybal/CyNLMM/archive/refs/heads/main.zip"><strong>Télécharger les sources</strong></a><br><sub>C++20 · CPU / Vulkan optionnel</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNLMM</h1>

Bibliothèque C++20 de locomotion par **Learned Motion Matching**, indépendante du moteur, pour intégrer l'animation de personnages à un moteur de jeu ou une application native. CyNNL 0.4.0 fournit l'inférence et l'entraînement ; Vulkan et Slang assurent le chemin GPU optionnel pour les foules.

> **0.1.0 · Distribution des sources**
>
> Compiler la bibliothèque et les outils en ligne de commande pour votre hôte. Consulter les [notes de version et limites documentées](VERSION.fr.md). Aucun paquet binaire précompilé ni application graphique n'est fourni ici.

## Fonctionnement

Un bake hors ligne transforme une banque procédurale ou BVH en asset `.cynlmm` versionné. Trois réseaux remplacent la banque d'animation résidente et la recherche du plus proche voisin :

| Réseau | Entrée → sortie | Rôle runtime |
| --- | --- | --- |
| Projector | 27 → 59 floats | Associer le mouvement souhaité à un état. |
| Stepper | 59 → 59 floats | Avancer l'état par un delta prédit. |
| Decompressor | 59 → 128 floats | Retrouver rotations, position des hanches, vitesse du root et contacts. |

Le Compressor sert uniquement à l'entraînement. Les assets runtime contiennent les trois autres réseaux, les normalisations et un squelette neutre de 21 os.

- **Personnages CPU :** simulation fixe à 60 Hz, contrôleur à ressorts, inertialisation, verrouillage des pieds par IK deux os et matrices monde via `CpuLmmSession`.
- **Foules GPU :** `VkLmmSession` enregistre les calculs dans le command buffer Vulkan hôte et expose les buffers de pose/matrices pour le skinning. L'hôte garde son device et sa queue. Ce chemin utilise l'inertialisation en espace pose sans le solveur CPU de verrouillage des pieds.
- **Outils hors ligne :** mouvements procéduraux, import/reciblage BVH, bake CPU, étapes supervisées GPU, presets tiny/balanced et export de scénario OBJ/CSV.
- **Intégration :** branchements de l'exécuteur et de l'allocateur hôte via CyNNL, cibles CMake et intégration optionnelle par paquet installé.

Les mesures initiales sur la banque procédurale donnent des assets de 152.8 Kio (`tiny`) et 525.1 Kio (`balanced`), pour des ratios mémoire de ×27.7 et ×12.8 face au matcher classique correspondant. Le tick de foule tiny enregistré sur RTX 3090 prend 0.55 ms GPU pour 10 000 agents. Ces chiffres dépendent des données et du matériel ; le [manuel précise la configuration et les comparaisons](Documentation/Documentation.html#/fr/performance).

---

## Installation

Obtenir **CyNNL 0.4.0**, CMake et un compilateur C++20, puis compiler les sources. Le CPU seul ne nécessite ni SDK Vulkan, ni Slang, Python, PyTorch ou CUDA.

Le manuel hors ligne est [Documentation/Documentation.html](Documentation/Documentation.html#/fr/overview). Cloner le dépôt ou extraire l'archive complète des sources, puis ouvrir ce fichier dans un navigateur. Garder son dossier `DocData/` à côté. La vue de fichiers GitHub affiche la source HTML au lieu d'exécuter le lecteur.

## Sources, compilation et bibliothèques nécessaires

### Prérequis

- CMake **3.25+ pour les presets fournis**, ou 3.23+ pour les commandes explicites.
- Compilateur C++20 : les indications existantes ciblent MSVC 17.10+, GCC 12+ ou Clang 16+.
- [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL), normalement dans `../CyNNL`, conservé intact.
- Ninja pour les presets ; sous Windows, utiliser le terminal développeur x64 de Visual Studio.
- Compilation GPU optionnelle : SDK Vulkan 1.3+ et `slangc`, détectés via CyNNL. Les backends dépendent des capacités du device et du driver.

### Récupérer les sources

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNLMM.git
cd CyNLMM
```

Choisir une révision de CyNNL avec la version de projet 0.4.0. Pour un autre emplacement, ajouter `-DCYNNL_DIR=/chemin/vers/CyNNL` à la configuration.

### Compiler et lancer

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
./build/cpu-release/cynlmm-bake --preset tiny --backend cpu --out locomotion.cynlmm
./build/cpu-release/cynlmm-bench --quick --asset locomotion.cynlmm
```

Sous Windows, les exécutables utilisent `.exe`. Pour le GPU, utiliser `vk-release` ; `cpu-debug` et `vk-debug` sont aussi disponibles. Les presets écrivent dans `build/<preset>/`.

<details>
<summary>Configuration explicite et intégration de la bibliothèque</summary>

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNLMM_ENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Lier `cynlmm::core` pour les sessions CPU, `cynlmm::bake` pour l'entraînement hors ligne et éventuellement `cynlmm::vk` pour les foules GPU. `CYNLMM_USE_INSTALLED_CYNNL=ON` sélectionne `find_package(CyNNL 0.4 CONFIG)`. Les règles d'installation/export de CyNLMM demandent des cibles CyNNL installées. Voir le [guide de compilation](Documentation/Documentation.html#/fr/quickstart) et l'[intégration CPU](Documentation/Documentation.html#/fr/cpu-runtime).

Le workflow CPU GitHub existant attend `CYNNL_REPO` et l'accès à cette dépendance. Ses étapes de compilation dépendent du checkout CyNNL ; une compilation sautée ne valide pas la bibliothèque.

</details>

---

## Licence

CyNLMM utilise la [licence MIT](LICENSE). Les copyrights existants du projet et des composants tiers restent applicables.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](Documentation/DocData/assets/licenses/CyNNL.txt) | Dépendance obligatoire d'inférence et d'entraînement. |
| [doctest](https://github.com/doctest/doctest) | [MIT](Documentation/DocData/assets/licenses/doctest.txt) | Tests via CyNNL, ou paquet doctest installé. |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OU MIT](Documentation/DocData/assets/licenses/Vulkan-Headers.txt) | Headers Vulkan optionnels, via CyNNL ou le SDK. |
| [volk](https://github.com/zeux/volk) | [MIT](Documentation/DocData/assets/licenses/volk.txt) | Chargeur Vulkan optionnel via CyNNL. |
| [Slang](https://github.com/shader-slang/slang) | [MIT et notices des composants](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur de shaders optionnel ; conserver les notices de la distribution choisie. |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération documentaire et lecteur distribué ; aucune dépendance du runtime C++. |
| [marked](https://github.com/markedjs/marked), [PrismJS](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [Notices MIT](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Compilation documentaire, coloration et assemblage. |

Ce tableau indexe les conditions des composants. Conserver les notices complètes des distributions exactes de dépendances et de SDK utilisées par votre application ; il ne les remplace pas.

## Références et liens

- [Manuel en français](Documentation/Documentation.html#/fr/overview) · [English manual](Documentation/Documentation.html#/en/overview).
- [Notes de version](VERSION.fr.md) · [Dépôt des sources](https://github.com/MrMybal/CyNLMM) · [Suivi des problèmes](https://github.com/MrMybal/CyNLMM/issues).
- Holden, Kanoun, Perepichka et Popa — *Learned Motion Matching*, SIGGRAPH 2020.

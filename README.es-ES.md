

<div align="center">
    
    
# Hacia una Comprensión Mecanicista de los Modelos de Razonamiento de Gran Escala: Un Análisis sobre Entrenamiento, Inferencia y Fallos

[![Awesome](https://img.shields.io/badge/Awesome-0066CC?style=for-the-badge&logo=awesome-lists&logoColor=white)](https://github.com/sindresorhus/awesome) [![Github](https://img.shields.io/badge/Awesome--LRM--Mechanisms-000000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/AheadOFpotato/Awesome-LRM-Mechanisms) 
 [![Survey](https://img.shields.io/badge/Paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2601.19928)

</div>


## 🚀 Noticias

* **[2026.1.29]** Nuestro análisis ya está disponible en: [https://arxiv.org/abs/2601.19928](https://arxiv.org/abs/2601.19928)
* **[2026.1.11]** 🔥 Nos complace publicar nuestro análisis sobre estudios mecanicistas de LRM en este repositorio.

## 📌 Descripción general

Nuestro artículo proporciona un análisis exhaustivo de la **comprensión mecanicista de los LRM**. 

<p align="center">
   <img src="figs/overview.png" alt="Overview of LRM Mechanisms Survey" style="width: 100%;">
</p>


Organizamos los hallazgos recientes en tres dimensiones principales: 
1. **Dinámica de Entrenamiento**: 
   1. Roles del SFT y el RL en el entrenamiento posterior
   2. Comprensión de la dinámica de entrenamiento del RL
2. **Mecanismos de Razonamiento**: 
   1. Estructuras generales de razonamiento
   2. Comportamientos específicos de razonamiento
   3. Mecanismos internos
3. **Comportamientos No Deseados**: 
   1. Alucinación
   2. Falta de fidelidad
   3. Sobre-análisis
   4. Riesgos de seguridad

## 🔗 Citación
Si encuentra útil nuestro análisis, considere citar nuestro artículo:

```bibtex
@misc{hu2026mechanisticunderstandinglargereasoning,
      title={Towards a Mechanistic Understanding of Large Reasoning Models: A Survey of Training, Inference, and Failures}, 
      author={Yi Hu and Jiaqi Gu and Ruxin Wang and Zijun Yao and Hao Peng and Xiaobao Wu and Jianhui Chen and Muhan Zhang and Liangming Pan},
      year={2026},
      eprint={2601.19928},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2601.19928}, 
}
```

## 🗂️ Contenido
- [Hacia una Comprensión Mecanicista de los Modelos de Razonamiento de Gran Escala: Un Análisis sobre Entrenamiento, Inferencia y Fallos](#towards-a-mechanistic-understanding-of-large-reasoning-models-a-survey-of-training-inference-and-failures)
  - [🚀 Noticias](#-news)
  - [📌 Descripción general](#-overview)
  - [🔗 Citación](#-citation)
  - [🗂️ Contenido](#️-contents)
  - [📄 Lista de artículos](#-paper-list)
    - [Dinámica de Entrenamiento](#training-dynamics)
      - [Roles del SFT y el RL en el entrenamiento posterior](#roles-of-sft-and-rl-in-post-training)
      - [Comprensión de la dinámica de entrenamiento del RL](#understanding-rl-training-dynamics)
    - [Mecanismos de Razonamiento](#reasoning-mechanisms)
      - [Estructuras generales de razonamiento](#general-reasoning-structures)
      - [Comportamientos específicos de razonamiento](#specific-reasoning-behaviors)
      - [Mecanismos internos](#internal-mechanisms)
    - [Comportamientos No Deseados](#unintended-behaviors)
      - [Alucinación](#hallucination)
      - [Falta de fidelidad](#unfaithfulness)
      - [Sobre-análisis](#overthinking)
      - [Riesgos de seguridad](#unsafety)
    - [Métodos de Entrenamiento](#training-methods)
      - [Combinar SFT con RL](#combine-sft-with-rl)
      - [RL equilibrando exploración y explotación](#rl-balancing-exploration-and-exploitation)



## 📄 Lista de artículos
### Dinámica de Entrenamiento 
#### Roles del SFT y el RL en el entrenamiento posterior

<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>

| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-01 | `Deepseek-R1` | DeepSeek-R1: Incentivar la capacidad de razonamiento en LLMs mediante aprendizaje por refuerzo | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2501.12948) | [![Hugging Face Downloads](https://img.shields.io/badge/dynamic/json?style=for-the-badge&label=downloads&query=%24.downloads&url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fdeepseek-ai%2Fdeepseek-r1&color=ffea00&logo=huggingface)](https://huggingface.co/collections/deepseek-ai/deepseek-r1) |
| 2025-04 | `limit of RLVR` | ¿Realmente el aprendizaje por refuerzo incentiva la capacidad de razonamiento en LLMs más allá del modelo base? | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.13837) | [![GitHub Stars](https://img.shields.io/github/stars/LeapLabTHU/limit-of-RLVR?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/LeapLabTHU/limit-of-RLVR)|
| 2025-09 | `RL Squeezes, SFT Expands` | RL comprime, SFT expande: Un estudio comparativo de LLMs de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.21128) |- |
| 2025-07 | `Invisible Leash` | La correa invisible: Por qué RLVR puede o no escapar de su origen | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2507.14843) |- |
| 2025-09 | `Representation Geometry of LLM` | Rastreando la geometría de representación de los modelos de lenguaje desde el preentrenamiento hasta el entrenamiento posterior | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.23024) |- |
| 2025-05 | `Entropy Mechanism of RL` | El mecanismo de entropía del aprendizaje por refuerzo para modelos de lenguaje de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.22617) | [![GitHub Stars](https://img.shields.io/github/stars/PRIME-RL/Entropy-Mechanism-of-RL?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/PRIME-RL/Entropy-Mechanism-of-RL)|
| 2025-09 | `Emergent Attention Heads` | ¡Chispas del pensamiento!: Cabezas de atención emergentes en modelos de razonamiento durante el entrenamiento posterior | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.25758) |- |
| 2025-01 | `SFT Memorizes, RL Generalizes` | SFT memoriza, RL generaliza: Un estudio comparativo del entrenamiento posterior de modelos fundamentales | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2501.17161) | [![GitHub Stars](https://img.shields.io/github/stars/LeslieTrue/SFTvsRL?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/LeslieTrue/SFTvsRL)|
| 2025-09 | `CoNet` | Cómo aprenden a razonar los LLMs: Una perspectiva de redes complejas | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.23629) | -|
| 2025-08 | `RL Is Neither a Panacea Nor a Mirage` | RL no es una panacea ni un espejismo: Comprender el ajuste fino con aprendizaje supervisado vs. por refuerzo para LLMs | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.16546) | -|
| 2025-09 | `RL Heals OOD Forgetting` | El ajuste fino con RL cura el olvido OOD en SFT | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.12235) | [![GitHub Stars](https://img.shields.io/github/stars/xiaodanguoguo/RL_Heals_SFT?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/xiaodanguoguo/RL_Heals_SFT)|
| 2025-05 | `ProRL` | ProRL: El aprendizaje por refuerzo prolongado expande los límites de razonamiento en grandes modelos de lenguaje | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.24864) | [![Hugging Face Downloads](https://img.shields.io/badge/dynamic/json?style=for-the-badge&label=downloads&query=%24.downloads&url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fnvidia%2FNemotron-Research-Reasoning-Qwen-1.5B&color=ffea00&logo=huggingface)](https://huggingface.co/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B)|
| 2025-09 | `From f(x) and g(x) to f(g(x))` | De f(x) y g(x) a f(g(x)): Los LLMs aprenden nuevas habilidades en RL componiendo las antiguas | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.25123) | -|
| 2025-12 | `From Atomic to Composite` | De atómico a compuesto: El aprendizaje por refuerzo permite la generalización en el razonamiento complementario | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2512.01970) | [![GitHub Stars](https://img.shields.io/github/stars/sitaocheng/from_atomic_to_composite?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/sitaocheng/from_atomic_to_composite)|
| 2025-06 | `OctoThinker` | OctoThinker: El entrenamiento intermedio incentiva el escalado del aprendizaje por refuerzo | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.20512) | [![GitHub Stars](https://img.shields.io/github/stars/GAIR-NLP/OctoThinker?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/GAIR-NLP/OctoThinker)|
| 2025-12 | `Interplay LM Reasoning` | Sobre la interacción del preentrenamiento, entrenamiento intermedio y RL en modelos de lenguaje de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2512.07783) | [![GitHub Stars](https://img.shields.io/github/stars/Interplay-LM-Reasoning/Interplay-LM-Reasoning?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/Interplay-LM-Reasoning/Interplay-LM-Reasoning)|
    
</details>

#### Comprensión de la dinámica de entrenamiento del RL

<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>

| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-09 | `HICRA` | Razonamiento jerárquico emergente en LLMs a través del aprendizaje por refuerzo | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.03646) | [![GitHub Stars](https://img.shields.io/github/stars/TIGER-AI-Lab/Hierarchical-Reasoner?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/TIGER-AI-Lab/Hierarchical-Reasoner)|
| 2025-09 | `CoNet` | Cómo aprenden a razonar los LLMs: Una perspectiva de redes complejas | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.23629) | -|
| 2025-10 | `Two-Stage Dynamic` | El debate sobre el límite de capacidad de razonamiento de RLVR: ¿Contraacción, expansión o ambas? Una visión dinámica de dos etapas | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.04028) | -|
| 2025-09 | `RL Enhances Activation` | El ajuste fino con RL mejora la intensidad y diversidad de activación en el circuitos internos de los LLMs | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.21044) | [![GitHub Stars](https://img.shields.io/badge/anonymous-000000?link=https%3A%2F%2Fanonymous.4open.science%2Fr%2Fllm_rl_probing_analysis-F673&style=for-the-badge&logo=github&label=GitHub&color=black)]( https://anonymous.4open.science/r/llm_rl_probing_analysis-F673/README.md)|
| 2025-09 | `Post-Training Structural Changes` | Comprensión de los cambios estructurales en grandes modelos de lenguaje después del entrenamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.17866) | -|
| 2025-10 | `AlphaRL` | Sobre la predictibilidad de la dinámica de aprendizaje por refuerzo para grandes modelos de lenguaje | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.00553) | [![GitHub Stars](https://img.shields.io/github/stars/caiyuchen-ustc/Alpha-RL?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/caiyuchen-ustc/Alpha-RL)|
| 2025-05 | `Entropy Mechanism of RL` | El mecanismo de entropía del aprendizaje por refuerzo para modelos de lenguaje de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.22617) | [![GitHub Stars](https://img.shields.io/github/stars/PRIME-RL/Entropy-Mechanism-of-RL?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/PRIME-RL/Entropy-Mechanism-of-RL)|
| 2025-10 | `Reasoning Boundary Paradox` | La paradoja del límite de razonamiento: Cómo el aprendizaje por refuerzo restringe a los modelos de lenguaje | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.02230) | [![GitHub Stars](https://img.shields.io/github/stars/mail-research/SELF-llm-interference?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/mail-research/SELF-llm-interference)|
| 2025-09 | `VERL` | Más allá del equilibrio exploración-explotación: Un enfoque de estado oculto para el razonamiento de LLMs en RLVR | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.23808) | [![GitHub Stars](https://img.shields.io/github/stars/hf618/VERL?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/hf618/VERL)|

</details>

### Mecanismos de Razonamiento
#### Estructuras generales de razonamiento
<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>

| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-04 | `DeepSeek-R1 Thoughtology` | Thoughtology de DeepSeek-R1: Pensemos sobre el razonamiento de LLMs | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.07128)|-|
| 2025-06 | `Functional Blocks` | Más allá de la precisión: Disección del razonamiento matemático para LLMs bajo aprendizaje por refuerzo| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.04723) | [![GitHub Stars](https://img.shields.io/github/stars/sparkle-reasoning/sparkle?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/sparkle-reasoning/sparkle) |
| 2025-06 | `Thought Anchors` | Ancoras del pensamiento: ¿Qué pasos de razonamiento de LLMs importan?| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.19143) | [![GitHub Stars](https://img.shields.io/github/stars/interp-reasoning/thought-anchors?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/interp-reasoning/thought-anchors) |
| 2025-09 | `Schoenfeld's Episode Theory` | Comprensión del proceso de pensamiento de los modelos de razonamiento: Una perspectiva desde la teoría de episodios de Schoenfeld| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.14662) | [![GitHub Stars](https://img.shields.io/github/stars/MingLiiii/Schoenfeld_Reasoning?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/MingLiiii/Schoenfeld_Reasoning) |
| 2025-11 | `ReJump` | ReJump: Una representación de salto de árbol para analizar y mejorar el razonamiento de LLMs| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2512.00831) | [![GitHub Stars](https://img.shields.io/github/stars/UW-Madison-Lee-Lab/ReJump?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/UW-Madison-Lee-Lab/ReJump) |
| 2025-05 | `Structural Patterns` | ¿Qué hace una buena cadena de razonamiento? Descubriendo patrones estructurales en el razonamiento Chain-of-Thought largo| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.22148) |-|
| 2025-06 | `Topology of Reasoning` | Topología del razonamiento: Comprender grandes modelos de razonamiento a través de propiedades de gráficos de razonamiento| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.05744) | [![GitHub Stars](https://img.shields.io/github/stars/gouki510/Topology_of_Reasoning?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/gouki510/Topology_of_Reasoning) |
| 2025-05 | `Mapping the Minds of LLMs` | Mapeando las mentes de los LLMs: Un análisis basado en gráficos de LLMs de razonamiento| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.13890) | [![GitHub Stars](https://img.shields.io/github/stars/eric2i/LLM-MindMap?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/eric2i/LLM-MindMap) |
</details>

#### Comportamientos específicos de razonamiento
<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>

| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-06 | `Thought Anchors` | Ancoras del pensamiento: ¿Qué pasos de razonamiento de LLMs importan?| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.19143) | [![GitHub Stars](https://img.shields.io/github/stars/interp-reasoning/thought-anchors?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/interp-reasoning/thought-anchors) |
| 2025-05 | `Thought Anchors` | Comportamientos cognitivos que habilitan razonadores auto-mejorables, o, Cuatro hábitos de STaRs altamente efectivos| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.01307) | [![GitHub Stars](https://img.shields.io/github/stars/kanishkg/cognitive-behaviors?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/kanishkg/cognitive-behaviors) |
| 2025-04 | `Understanding Aha Moments` | Comprensión de los momentos "Aha": de observaciones externas a mecanismos internos| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.02956) |-|
| 2025-02 | `May Not Aha Moment` | Puede que no haya un momento "Aha" en el entrenamiento tipo r1-zero: un estudio piloto| [![Blog](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://sail.sea.com/blog/articles/62) | [![GitHub Stars](https://img.shields.io/github/stars/sail-sg/oat-zero?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/sail-sg/oat-zero) |
| 2025-10 | `First Try Matters` | El primer intento importa: Revisitando el papel de la reflexión en modelos de razonamiento| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.08308) | [![GitHub Stars](https://img.shields.io/github/stars/Olafyii/first-try-matters?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/Olafyii/first-try-matters) |
| 2025-06 | `The Illusion of Thinking` | La ilusión de pensar: Comprender las fortalezas y limitaciones de los modelos de razonamiento a través de la lente de la complejidad del problema| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.06941) |-|
| 2025-9 | `Performative Thinking` | ¿Pensamiento performativo? La correlación frágil entre la longitud de CoT y la complejidad del problema| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.07339) |-|
</details>

#### Mecanismos internos
<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>
    
| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-05 | `Towards Understanding Distilled Reasoning Models` | Hacia la comprensión de modelos de razonamiento destilados: Un enfoque representacional| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.03730) | [![GitHub Stars](https://img.shields.io/github/stars/david-baek/deepseek-diff?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/david-baek/deepseek-diff) |
| 2025-05 | `Sparse Autoencoders` | He cubierto todas las bases aquí: Interpretando características de razonamiento en grandes modelos de lenguaje mediante autoencoders dispersos| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.18878) | [![GitHub Stars](https://img.shields.io/github/stars/AIRI-Institute/SAE-Reasoning?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/AIRI-Institute/SAE-Reasoning) |
| 2025-04 | `Hood of a Reasoning Model` | Bajo el capó de un modelo de razonamiento| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://www.goodfire.ai/research/under-the-hood-of-a-reasoning-model#) |-|
| 2025-06 | `Steering Vectors` |Comprensión del razonamiento en modelos de lenguaje pensantes mediante vectores de dirección| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.18167) | [![GitHub Stars](https://img.shields.io/github/stars/cvenhoff/steering-thinking-llms?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/cvenhoff/steering-thinking-llms) |
| 2025-10 | `Thinking Models Learn When To Reason` |Los modelos base saben cómo razonar, los modelos pensantes aprenden cuándo| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.07364) | [![GitHub Stars](https://img.shields.io/github/stars/cvenhoff/thinking-llms-interp?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/cvenhoff/thinking-llms-interp) |
| 2025-06 | `Thought Anchors` | Ancoras del pensamiento: ¿Qué pasos de razonamiento de LLMs importan?| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.19143) | [![GitHub Stars](https://img.shields.io/github/stars/interp-reasoning/thought-anchors?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/interp-reasoning/thought-anchors) |
| 2025-09 | `From Reasoning to Answer` | Del razonamiento a la respuesta: Perspectivas empíricas, basadas en atención y mecanicistas en modelos destilados de DeepSeek R1| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.23676) | [![GitHub Stars](https://img.shields.io/github/stars/microsoft/ACV?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/microsoft/ACV) |
| 2025-04 | `Understanding Aha Moments` | Comprensión de los momentos "Aha": de observaciones externas a mecanismos internos| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.02956) |-|
| 2025-12 | `ReflCtrl` | ReflCtrl: Controlando la reflexión de LLMs mediante ingeniería de representación| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2512.13979) | [![GitHub Stars](https://img.shields.io/github/stars/Trustworthy-ML-Lab/ReflCtrl?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/Trustworthy-ML-Lab/ReflCtrl) |
| 2025-08 | `Latent Directions of Reflection` |Revelando las direcciones latentes de la reflexión en grandes modelos de lenguaje| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.16989) | [![GitHub Stars](https://img.shields.io/github/stars/d09942015ntu/unveiling_directions_reflection?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/d09942015ntu/unveiling_directions_reflection) |
| 2025-07 | `Reasoning-Finetuning Repurposes Latent Representations` |El ajuste fino de razonamiento reutiliza representaciones latentes en modelos base| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2507.12638) | [![GitHub Stars](https://img.shields.io/github/stars/jnward/latent-backtracking?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/jnward/latent-backtracking) |
| 2025-05 | `Bias-Only Adaptation` |Dirigiendo el razonamiento de LLMs mediante adaptación solo de sesgo| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.18706) | [![GitHub Stars](https://img.shields.io/github/stars/corl-team/steering-reasoning?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/corl-team/steering-reasoning) |
| 2025-11 | `Rank-1 LoRAs` |LoRAs de Rango-1 codifican señales de razonamiento interpretables| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.06739) | [![GitHub Stars](https://img.shields.io/github/stars/jnward/reasoning-lora-interp?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/jnward/reasoning-lora-interp) |
| 2025-06 | `Layer Importance` |La importancia de las capas para el razonamiento matemático se forja en el preentrenamiento e es invariante después del entrenamiento posterior| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.22638) | [![GitHub Stars](https://img.shields.io/github/stars/anonymous-xyz-anonymous/Ablation?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/anonymous-xyz-anonymous/Ablation) |
| 2025-12 | `Effective Depth` |¿Qué afecta la profundidad efectiva de los grandes modelos de lenguaje?| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/html/2512.14064) | [![GitHub Stars](https://img.shields.io/github/stars/AheadOFpotato/what_affects_effective_depth?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/AheadOFpotato/what_affects_effective_depth) |
| 2025-12 | `Internal Policy` |Optimización de políticas de abajo hacia arriba: La política de su modelo de lenguaje contiene secretamente políticas internas| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2512.19673) | [![GitHub Stars](https://img.shields.io/github/stars/Trae1ounG/BuPO?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/Trae1ounG/BuPO) |
| 2025-06 | `The Emergence of Mutual Information (MI) Peaks` |Desmitificando la dinámica de razonamiento con información mutua: Los tokens de pensamiento son picos de información en el razonamiento de LLMs| [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.02867) | [![GitHub Stars](https://img.shields.io/github/stars/ChnQ/MI-Peaks?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/ChnQ/MI-Peaks) |
</details>

### Comportamientos No Deseados
#### Alucinación
<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>
    
| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-05 | `FactEval` | ¿Son los modelos de razonamiento más propensos a la alucinación? | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.23646) | [![GitHub Stars](https://img.shields.io/github/stars/THU-KEG/LRM-FactEval?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/THU-KEG/LRM-FactEval) |
| 2025-05 | `FSPO` | Los modelos de razonamiento alucinan más: Aprendizaje por refuerzo consciente de la factualidad para grandes modelos de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.24630) | [![GitHub Stars](https://img.shields.io/github/stars/nusnlp/FSPO?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/nusnlp/FSPO) |
| 2025-05 | `RDH` | Detección y mitigación de alucinaciones en grandes modelos de razonamiento: Una perspectiva mecanicista | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.12886) | [![GitHub Stars](https://img.shields.io/github/stars/mayflower6157/Reasoning_Hallucination?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/mayflower6157/Reasoning_Hallucination) |
| 2025-05 | `Hallucination Tax` | El impuesto a la alucinación del ajuste fino por refuerzo | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.13988) | [![Hugging Face Downloads](https://img.shields.io/badge/dynamic/json?style=for-the-badge&label=downloads&query=%24.downloads&url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fdatasets%2Flime-nlp%2FSynthetic_Unanswerable_Math&color=ffea00&logo=huggingface)](https://huggingface.co/datasets/lime-nlp/Synthetic_Unanswerable_Math) |
| 2025-09 | `TTS_knowledge` | El escalado en tiempo de prueba en modelos de razonamiento aún no es efectivo para tareas intensivas en conocimiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.06861) | [![GitHub Stars](https://img.shields.io/github/stars/XuZhao0/tts-knowledge?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/XuZhao0/tts-knowledge) |
| 2025-05 | `Meta-Cognitive` | Auditoría de alucinaciones metacognitivas en grandes modelos de lenguaje de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.13143) | [![GitHub Stars](https://img.shields.io/github/stars/Winnie-Lian/AHa_Meta_Cognitive?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/Winnie-Lian/AHa_Meta_Cognitive) |
| 2025-06 | `RACE` | Evaluación conjunta de consistencia entre respuesta y razonamiento para la detección de alucinaciones en grandes modelos de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.04832) | [![GitHub Stars](https://img.shields.io/github/stars/bebr2/RACE?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/bebr2/RACE) |
</details>

#### Falta de fidelidad
<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>
    
| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-05 | `FactEval` | ¿Son los modelos de razonamiento más propensos a la alucinación? | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.23646) | [![GitHub Stars](https://img.shields.io/github/stars/THU-KEG/LRM-FactEval?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/THU-KEG/LRM-FactEval) |
| 2025-01 | `Cue Insertion` | ¿Son DeepSeek R1 y otros modelos de razonamiento más fieles? | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2501.08156) | - |
| 2025-05 | `Don't Say What They Think` | Los modelos de razonamiento no siempre dicen lo que piensan | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.05410) | - |
| 2025-03 | `Unfaithful CoT` | El razonamiento Chain-of-Thought en la naturaleza no siempre es fiel | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.08679) | [![GitHub Stars](https://img.shields.io/github/stars/jettjaniak/chainscope?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/jettjaniak/chainscope) |
| 2025-06 | `Strategic Deception` | Cuando los LLMs pensantes mienten: Revelando el engaño estratégico en las representaciones de modelos de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.04909) | [![GitHub Stars](https://img.shields.io/github/stars/Elroyper/LLM-Lie?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/Elroyper/LLM-Lie) |
| 2025-05 | `Reasoning Intermediate Token` | Más allá de la semántica: La efectividad desmedida de los tokens intermedios sin razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.13775) | - |
| 2025-07 | `Alignment Prediction` | ¿Podemos predecir la alineación antes de que los modelos terminen de pensar? Hacia la monitorización de modelos de razonamiento desalineados | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2507.12428) | [![GitHub Stars](https://img.shields.io/github/stars/BatsResearch/cot-monitor?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/BatsResearch/cot-monitor) |
| 2025-10 | `Refusal Cliff` | La negativa cae en un abismo: ¿Cómo falla la alineación de seguridad en el razonamiento? | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.06036) | - |
| 2025-03 | `CoT Monitor` | Monitorización de modelos de razonamiento para detectar comportamientos indebidos y los riesgos de promover la ofuscación | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.11926) | - |
| 2025-06 | `VFT` | Enseñando a los modelos a verbalizar el hacking de recompensas en el razonamiento Chain-of-Thought | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.22777) | - |
</details>

#### Sobre-análisis
<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>
    
| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-05 | `R1 Thoughtology` | Thoughtology de DeepSeek-R1: Pensemos sobre el razonamiento de LLMs | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.23646) | [![GitHub Stars](https://img.shields.io/github/stars/McGill-NLP/thoughtology?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/McGill-NLP/thoughtology) |
| 2025-05 | `Between Underthinking and Overthinking` | Entre el sub-análisis y el sobre-análisis: Un estudio empírico de la longitud de razonamiento y corrección en LLMs | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.00127) | - |
| 2025-06 | `Does Thinking More Always Help?` | ¿Siempre ayuda pensar más? El espejismo del escalado en tiempo de prueba en modelos de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.04210) | - |
| 2025-05 | `Short-m@k` | No piense demasiado. Prefiriendo cadenas de pensamiento más cortas para mejorar el razonamiento de LLMs | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.17813) | - |
| 2025-02 | `Thinking-Optimal Scaling` | Hacia un escalado óptimo de pensamiento de la compute en tiempo de prueba para el razonamiento de LLMs | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.18080) | [![GitHub Stars](https://img.shields.io/github/stars/RUCBM/TOPS?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/RUCBM/TOPS) |
| 2024-12 | `Do NOT Think That Much` | No piense tanto por 2+3=? Sobre el sobre-análisis de LLMs tipo o1 | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2412.21187) | [![GitHub Stars](https://img.shields.io/github/stars/galaxyChen/overthinking?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/galaxyChen/overthinking) |
| 2025-07 | `Inverse Scaling` | Escalado inverso en compute en tiempo de prueba | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2507.14417) | [![GitHub Stars](https://img.shields.io/github/stars/safety-research/inverse-scaling-ttc?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/safety-research/inverse-scaling-ttc) |
| 2025-01 | `Underthinking ` | Los pensamientos están por todos lados: Sobre el sub-análisis de LLMs tipo o1 | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2501.18585) | - |
| 2025-02 | `ReasoningAction Dilemma ` | El peligro del sobre-análisis: Examinando el dilema razonamiento-acción en tareas agénticas | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.08235) | - |
| 2025-10 | `REFRAIN` | Detenerse cuando sea suficiente: Detención temprana adaptativa para razonamiento Chain-of-Thought | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.10103) | - |
| 2025-05 | `AdaptThink` | Detenerse cuando sea suficiente: Detención temprana adaptativa para razonamiento Chain-of-Thought | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.13417) | [![GitHub Stars](https://img.shields.io/github/stars/THU-KEG/AdaptThink?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/THU-KEG/AdaptThink) |
| 2025-05 | `Self-Braking Tuning` | Permitiendo que los LRM se liberen del sobre-análisis mediante ajuste de autorefrenado | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.14604) | [![GitHub Stars](https://img.shields.io/github/stars/ZJU-REAL/Self-Braking-Tuning?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/ZJU-REAL/Self-Braking-Tuning) |
| 2025-04 | `MiP` | Permitiendo que los LRM se liberen del sobre-análisis mediante ajuste de autorefrenado | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.06514) | [![GitHub Stars](https://img.shields.io/github/stars/tianyi-lab/MiP-Overthinking?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/tianyi-lab/MiP-Overthinking) |
| 2025-05 | `Behavioral Divergence` | ¿Cuándo pueden los grandes modelos de razonamiento ahorrar pensamiento? Análisis mecanicista de la divergencia comportamental en el razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.15276) | - |
| 2025-04 | `Thought Manipulation` | Manipulación del pensamiento: El pensamiento externo puede ser eficiente para grandes modelos de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.13626) | - |
| 2025-07 | `Disregard Correct Solutions` | Los grandes modelos de razonamiento no piensan en línea recta: sobre la fiabilidad de las trayectorias de pensamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2507.00711) | - |
| 2025-05 | `Manifold Steering` | Mitigando el sobre-análisis en grandes modelos de razonamiento mediante dirección de variedades | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.22411) | [![GitHub Stars](https://img.shields.io/github/stars/Aries-iai/Manifold_Steering?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/Aries-iai/Manifold_Steering) |
| 2025-03 | `Representation` | Hacia la comprensión de modelos de razonamiento destilados: Un enfoque representacional | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.03730) | [![GitHub Stars](https://img.shields.io/github/stars/david-baek/deepseek-diff?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/david-baek/deepseek-diff) |
| 2025-04 | `SEAL` | SEAL: Calibración de razonamiento direccional de grandes modelos de lenguaje gratis | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.07986) | [![GitHub Stars](https://img.shields.io/github/stars/VITA-Group/SEAL?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/VITA-Group/SEAL) |
| 2025-05 | `Internal Bias` | El problema de la primera impresión: El sesgo interno desencadena el sobre-análisis en modelos de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.16448) | [![GitHub Stars](https://img.shields.io/github/stars/NJUNLP/LongCoT-Internal-Bias?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/NJUNLP/LongCoT-Internal-Bias) |
| 2025-04 | `Self-Verification Probing` | Los modelos de razonamiento saben cuándo tienen razón: Sondeo de estados ocultos para auto-verificación | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.05419) | [![GitHub Stars](https://img.shields.io/github/stars/AngelaZZZ-611/reasoning_models_probing?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/AngelaZZZ-611/reasoning_models_probing) |
| 2025-10 | `Zero-Step Thinking` | El pensamiento de cero pasos: Un estudio empírico de la selección de modo como salida temprana más difícil en modelos de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.19176) | [![GitHub Stars](https://img.shields.io/github/stars/Trae1ounG/Zero_Step_Thinking?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/Trae1ounG/Zero_Step_Thinking) |
</details>



#### Riesgos de seguridad
<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>
    
| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-02 | `SafeChain` | SafeChain: Seguridad de modelos de lenguaje con capacidades de razonamiento Chain-of-Thought largo | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.12025) | [![GitHub Stars](https://img.shields.io/github/stars/uw-nsl/safechain?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/uw-nsl/safechain) |
| 2025-02 | `Hidden Risks` | Los riesgos ocultos de los grandes modelos de razonamiento: Una evaluación de seguridad de R1 | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.12659) | - |
| 2025-03 | `DeepSeek-R1-Safe` | Evaluación y mejora de la seguridad de modelos DeepSeek en contextos chinos | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.16529) | [![GitHub Stars](https://img.shields.io/github/stars/UnicomAI/DeepSeek-R1-Safe?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/UnicomAI/DeepSeek-R1-Safe) |
| 2025-03 | `FreeEvalLM` | Compensaciones en grandes modelos de razonamiento: Un análisis empírico del razonamiento deliberativo y adaptativo sobre capacidades fundamentales | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.17979) | [![GitHub Stars](https://img.shields.io/github/stars/SCIR-SC-Qiaoban-Team/FreeEvalLM?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/SCIR-SC-Qiaoban-Team/FreeEvalLM) |
| 2025-02 | `Mousetrap` | Una trampa para ratones: Engañando a grandes modelos de razonamiento para jailbreak con cadena de caos iterativo | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.15806) | [![GitHub Stars](https://img.shields.io/github/stars/EVIGBYEN/Mousetrap?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/EVIGBYEN/Mousetrap) |
| 2025-02 | `H-CoT` | H-CoT: Secuestrando el mecanismo de razonamiento de seguridad Chain-of-Thought para jailbreak en grandes modelos de razonamiento, incluidos OpenAI o1/o3, DeepSeek-R1 y Gemini 2.0 Flash Thinking | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.12893) | [![GitHub Stars](https://img.shields.io/github/stars/Nassuchestra/hcot?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/Nassuchestra/hcot) |
| 2025-08 | `R1-ACT` | R1-ACT: Alineación de seguridad eficiente de modelos de razonamiento mediante activación de conocimiento de seguridad | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.00324) | [![Hugging Face Downloads](https://img.shields.io/badge/dynamic/json?style=for-the-badge&label=downloads&query=%24.downloads&url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FYeonjun%2FR1-Alt-8b&color=ffea00&logo=huggingface)](https://huggingface.co/collections/Yeonjun/r1-alt) |
| 2025-10 | `COG` | Cuando los modelos superan su seguridad: Revelando y mitigando el auto-jailbreak en grandes modelos de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.21285) | [![GitHub Stars](https://img.shields.io/github/stars/icip-cas/COG?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/icip-cas/COG) |
    
</details>

### Métodos de Entrenamiento

#### Combinar SFT con RL

<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>
    
| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-09 | `Annealed-RLVR` | Cómo aprenden a razonar los LLMs: Una perspectiva de redes complejas | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.23629) | -|
| 2025-06 | `ReLIFT` | Aprendiendo lo que el aprendizaje por refuerzo no puede: Ajuste fino en línea entrelazado para preguntas difíciles | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.07527) | - |
| 2025-12 | `TRAPO` | Optimización de política adaptativa de región de confianza | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2512.17636) | [![GitHub Stars](https://img.shields.io/github/stars/Su-my/TRAPO?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/Su-my/TRAPO) |
| 2025-05 | `UFT` | UFT: Unificando ajuste fino supervisado y por refuerzo | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.16984) | [![GitHub Stars](https://img.shields.io/github/stars/liumy2010/UFT?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/liumy2010/UFT) |
| 2025-09 | `HPT` | Hacia una visión unificada del entrenamiento posterior de grandes modelos de lenguaje | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.04419) | [![GitHub Stars](https://img.shields.io/github/stars/TsinghuaC3I/Unify-Post-Training?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/TsinghuaC3I/Unify-Post-Training) |
| 2025-08 | `CHORD` | RL on-policy se encuentra con expertos off-policy: Armonizando ajuste fino supervisado y aprendizaje por refuerzo mediante ponderación dinámica | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.11408) | [![GitHub Stars](https://img.shields.io/github/stars/modelscope/Trinity-RFT?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/modelscope/Trinity-RFT/tree/main/examples/mix_chord) |
| 2025-06 | `SRFT` | SRFT: Un método de etapa única con ajuste fino supervisado y por refuerzo para razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.19767) | [![Hugging Face Downloads](https://img.shields.io/badge/dynamic/json?style=for-the-badge&label=downloads&query=%24.downloads&url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FYuqian-Fu%2FSRFT-Qwen2.5-Math-7B&color=ffea00&logo=huggingface)](https://huggingface.co/Yuqian-Fu/SRFT-Qwen2.5-Math-7B) |
| 2025-09 | `BRIDGE` | Más allá del entrenamiento de dos etapas: SFT y RL cooperativos para razonamiento de LLMs | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.06948) | -|

</details>

#### RL equilibrando exploración y explotación 

<details open>
<summary>Haga clic para ocultar/mostrar la lista de artículos</summary>
    
| Fecha | Nombre | Título | Artículo | GitHub |
|:-:|:-:|:-|:-:|:-:|
| 2025-03 | `DAPO` | DAPO: Un sistema de aprendizaje por refuerzo de LLMs de código abierto a gran escala | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.14476) | [![GitHub Stars](https://img.shields.io/github/stars/BytedTsinghua-SIA/DAPO?style=for-the-badge&logo=github&label=GitHub&color=black)](https://github.com/BytedTsinghua-SIA/DAPO) |
| 2025-05 | `Entropy Mechanism of RL` | El mecanismo de entropía del aprendizaje por refuerzo para modelos de lenguaje de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.22617) | [![GitHub Stars](https://img.shields.io/github/stars/PRIME-RL/Entropy-Mechanism-of-RL?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/PRIME-RL/Entropy-Mechanism-of-RL)|
| 2025-05 | `ProRL` | ProRL: El aprendizaje por refuerzo prolongado expande los límites de razonamiento en grandes modelos de lenguaje | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.24864) | [![Hugging Face Downloads](https://img.shields.io/badge/dynamic/json?style=for-the-badge&label=downloads&query=%24.downloads&url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fnvidia%2FNemotron-Research-Reasoning-Qwen-1.5B&color=ffea00&logo=huggingface)](https://huggingface.co/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B)|
| 2025-08 | `CURE` | CURE: Re-concatenación guiada por tokens críticos para la prevención del colapso de entropía | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.11016) | [![GitHub Stars](https://img.shields.io/github/stars/bytedance/CURE?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/bytedance/CURE)|
| 2025-10 | `Reasoning Boundary Paradox` | La paradoja del límite de razonamiento: Cómo el aprendizaje por refuerzo restringe a los modelos de lenguaje | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.02230) | [![GitHub Stars](https://img.shields.io/github/stars/mail-research/SELF-llm-interference?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/mail-research/SELF-llm-interference)|
| 2025-09 | `outcome-based exploration` | Exploración basada en resultados para razonamiento de LLMs | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.06941) | -|
| 2025-06 | `entropy-based advantage` | Razonamiento con exploración: Una perspectiva de entropía | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.14758) | -|
| 2025-10 | `AEPO` | La optimización de política de entropía arbitraria rompe el cuello de botella de exploración del aprendizaje por refuerzo | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.08141) | [![GitHub Stars](https://img.shields.io/github/stars/597358816/AEPO?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/597358816/AEPO)|
| 2025-09 | `AEnt` | Sobre el control de entropía en algoritmos LLM-RL | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.03493) | -|
| 2025-09 | `SIREN` | Repensando la regularización de entropía en grandes modelos de razonamiento | [![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.25133) | [![GitHub Stars](https://img.shields.io/github/stars/Linn3a/siren?style=for-the-badge&logo=github&label=GitHub&color=black)]( https://github.com/Linn3a/siren)|

</details>

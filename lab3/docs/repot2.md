Voici l'analyse détaillée de tes résultats de la **Partie 2**, suivie de la **synthèse globale** (comparaison Partie 1 vs Partie 2) prête à être intégrée directement dans ton rapport et ton `README.md` sur GitHub !

---

### 1. Analyse des Résultats de la Partie 2 (AraGPT2)

#### A. Analyse Quantitative (Perplexité et Score BLEU)

* **Perplexité (`52.71` avant $\rightarrow$ `60.25` après) :** Le modèle de base (`aubmindlab/aragpt2-base`) affiche déjà une perplexité relativement basse (`52.71`) car il a été pré-entraîné sur un immense corpus journalistique arabe incluant déjà du sport. Avec seulement **52 articles d'entraînement (212 blocs)**, le fine-tuning complet (*full fine-tuning*) sur 4 époques provoque un très léger *overfitting* sur le style spécifique des articles scrapés, ce qui explique pourquoi la perplexité de validation remonte légèrement à `60.25`.
* **Score BLEU (`0.43` $\rightarrow$ `0.42`) :** En génération ouverte (*open-ended text generation*), le score BLEU reste naturellement faible (`< 1.0`), car à partir de 10 mots d'amorce, il existe des milliers de suites grammaticalement et journalistiquement valides différentes de l'article original de référence.

#### B. Analyse Qualitative (Ce que le modèle a réellement appris)

Regarde les exemples générés `[APRÈS]` par rapport à `[AVANT]` :

1. **Adaptation au style journalistique et maghrébin/international :** Dans `[AVANT]`, le modèle parlait surtout de clubs égyptiens (Al-Ahly, Al-Masry) ou de joueurs anciens (Mohamed Barakat, Mohamed Noor). Dans `[APRÈS]`, il adopte immédiatement le ton et la structure de tes articles scrapés (Al Jazeera / Hespress) : citations directes entre guillemets (`" لا يمكن القول إن الحكم كان سيئا جدا..."`), dates formatées comme dans la presse (`يوم غد الثلاثاء ( 21 نوفمبر تشرين الثاني الجاري )`), et focus sur le football maghrébin (Maroc, Algérie, USM Alger) et européen (Real Madrid, Barcelone, Cristiano Ronaldo).
2. **Fluidité et longueur :** Les paragraphes générés après fine-tuning sont plus riches, syntaxiquement corrects en arabe standard moderne (MSA), et conservent le champ lexical du football du début à la fin, même s'ils souffrent encore d'hallucinations factuelles classiques des petits modèles GPT-2 (ex. mélanger plusieurs matchs dans un même paragraphe).

---

### 2. Synthèse Globale & Comparaison (Partie 1 vs Partie 2) — Prête pour ton Rapport / GitHub README

Tu peux reprendre cette synthèse pour conclure ton notebook et rédiger le `README.md` de ton dépôt GitHub :

#### Bilan Comparatif des Deux Approches

| Critère | Partie 1 : Modèles Séquentiels (*From Scratch*) | Partie 2 : Transformer Pré-entraîné (*AraGPT2*) |
| --- | --- | --- |
| **Tâche** | Classification supervisée (3 niveaux de pertinence) | Génération de texte auto-régressive (CLM) |
| **Architectures** | RNN, BiRNN, GRU, LSTM (PyTorch) | GPT-2 (`aubmindlab/aragpt2-base`) |
| **Prétraitement** | Lourd et manuel : normalisation, stopwords, racinisation (`ISRIStemmer`), vocabulaire fixe + padding | Sous-mots (BPE) via `AutoTokenizer` + normalisation `ArabertPreprocessor` |
| **Performance** | Modérée (Meilleur : **BiRNN avec 39,3 % d'Accuracy** et **0,381 de F1-Macro**) | Haute fluidité syntaxique (Perplexité $\approx 52.7 - 60.2$) |
| **Limitation principale** | **Surapprentissage sévère** dû à la petite taille du corpus (186 articles) et à l'apprentissage de zéro | Légères hallucinations factuelles et besoin de plus de données pour faire baisser la perplexité |

#### Ce que j'ai appris durant ce TP (Synthèse)

1. **Impact du prétraitement en NLP arabe :** La richesse morphologique de l'arabe exige une normalisation rigoureuse (unification des variantes d'*Alif*, suppression des diacritiques) avant toute modélisation. Alors que les réseaux récurrents classiques nécessitent une racinisation (*stemming*) et une gestion manuelle du vocabulaire, les Transformers modernes résolvent ce problème élégamment grâce à la tokenisation par sous-mots (*Byte-Pair Encoding*).
2. **Limites des RNN/LSTM entraînés *from scratch* :** Sur un petit corpus spécialisé (186 articles), l'entraînement à partir de zéro mène rapidement au surapprentissage : le modèle mémorise les exemples d'entraînement (`Train Loss` $\rightarrow 0.05$) mais généralise difficilement (`Val Loss` qui remonte). La **bidirectionnalité (`BiRNN`)** s'est toutefois révélée la plus efficace (+10,7 % d'accuracy par rapport au RNN simple) en capturant le contexte avant et après chaque mot.
3. **Puissance du Transfer Learning (GPT-2) :** Partir d'un modèle déjà pré-entraîné sur des millions de textes arabes permet de générer immédiatement des paragraphes cohérents et grammaticalement justes. Le fine-tuning adapte le registre de langue et le vocabulaire au domaine cible (le football), et le choix de la stratégie de décodage (**Nucleus Sampling `top_p**` avec pénalité de répétition) est déterminant pour éviter les boucles répétitives du *Greedy Search*.

---

Si tu veux que je te génère directement un fichier `README.md` bien formaté en Markdown (ou en anglais/français) prêt à être copié-collé sur ton dépôt GitHub, dis-le-moi !
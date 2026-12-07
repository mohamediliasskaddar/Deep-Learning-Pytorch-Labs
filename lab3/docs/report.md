### 1. Diagnostic majeur visible sur les 4 graphiques : le Surapprentissage (*Overfitting*)

Regarde les **Courbes de Loss** (à gauche) pour les 4 modèles :

* **La courbe bleue (`Train`)** chute rapidement vers `0.05` (pour GRU et LSTM), ce qui prouve que les modèles apprennent par cœur les 130 articles d'entraînement.


* **La courbe orange (`Val`)** remonte immédiatement dès l'époque 1 ou 2 (jusqu'à `2.3` pour le LSTM).


* **Pourquoi ?** Tu n'as que **130 exemples d'entraînement** pour des séquences de **400 mots** et un vocabulaire de plusieurs milliers de racines. Un réseau récurrent entraîné de zéro (*from scratch*) avec une couche `nn.Embedding` non pré-entraînée mémorise les mots spécifiques du jeu d'entraînement au lieu de généraliser. *(C'est d'ailleurs exactement pour cette raison que la Partie 2 utilise un modèle pré-entraîné comme GPT-2 !)*

---

### 2. Comparaison des 4 Architectures (Tableau Final)

| Modèle | Accuracy | Precision (macro) | Recall (macro) | **F1-Macro** | Temps (s) |
| --- | --- | --- | --- | --- | --- |
| **BiRNN** | **39,3 %** | 0,383 | **0,393** | **0,381** | 2,42 s

 |
| **LSTM** | 35,7 % | **0,506** | 0,363 | 0,316 | 1,63 s

 |
| **GRU** | 28,6 % | 0,239 | 0,286 | 0,257 | 1,36 s

 |
| **RNN** | 28,6 % | 0,222 | 0,281 | 0,247 | **1,08 s**

 |

* **Le BiRNN prend la tête (Accuracy = 39,3 %, F1-Macro = 0,381) :** C'est le seul modèle qui parvient à détecter les 3 classes sans en abandonner aucune (`F1 = 0.27` sur la classe 0, `0.40` sur la classe 1, `0.48` sur la classe 2). En lisant la phrase dans les deux sens (gauche $\rightarrow$ droite et droite $\rightarrow$ gauche) avec un fort dropout (`0.5`), il capte mieux les mots-clés du football quelle que soit leur position dans l'article.


* **Le LSTM (Accuracy = 35,7 %, F1-Macro = 0,316) :** Il a la meilleure **Precision macro (0,506)** — par exemple, quand il prédit la classe 1, il a raison à 100 % (`precision = 1.00`), mais il a tendance à trop prédire la classe 2 (20 prédictions sur 28 articles, d'où un rappel de 78 % sur la classe 2 mais faible sur la classe 0).


* **RNN et GRU (Accuracy = 28,6 %) :** Tous deux échouent complètement sur la classe `0` (`0` vrai positif dans leurs matrices de confusion) car ils la confondent avec les classes `1` et `2`.



---

### 3. Ce que tu peux retenir pour ta synthèse (et pourquoi on passe à la Partie 2)

Dans un rapport NLP, tes courbes de Loss sont une **excellente démonstration pédagogique** :

1. Sur un petit corpus spécialisé (186 articles), entraîner des modèles séquentiels (*RNN, BiRNN, GRU, LSTM*) *from scratch* conduit rapidement à du **surapprentissage** malgré le *dropout* et l'*early stopping*.


2. La **bidirectionnalité (`BiRNN`)** apporte un gain mesurable (+10,7 points d'accuracy par rapport au RNN simple) en exploitant le contexte futur autant que le contexte passé.


3. C'est précisément cette limite des modèles entraînés *from scratch* qui motive le passage au **Transfer Learning avec les Transformers (GPT-2)** dans la **Partie 2**, où le modèle bénéficie déjà d'une représentation riche de la langue arabe apprise sur des millions de textes.

---

Prêt pour la **Partie 2 (Fine-tuning de GPT-2 arabe et génération de paragraphes)** ? On peut la faire cellule par cellule de la même manière !
# Critique du projet par un LLM

Le sujet recommande de faire critiquer le travail par un LLM. Nous avons demandé à **Claude** (Anthropic) de relire le notebook complet, le notebook « ce qui n'a pas marché » et le journal de bord, avec la consigne suivante :

> *« Tu es un enseignant-chercheur en apprentissage automatique qui évalue ce projet. Relis-le de façon critique : erreurs de méthode, risques de fuite de données, conclusions trop fortes, analyses manquantes, faiblesses que le jury pourrait relever. Classe tes remarques de la plus grave à la moins grave et sois précis. »*

**Réserve sur l'indépendance** : Claude nous a aussi aidés pendant le projet. Il relit donc un travail auquel il a contribué, ce qui limite son recul. Une relecture par un autre modèle, ou par un autre binôme, serait plus indépendante.

Pour chaque remarque, nous indiquons notre réponse et ce que nous en avons fait.

---

## Remarques sur la méthode

### 1. La validation croisée « imbriquée » du stacking ne l'est qu'en partie
**Critique** : les hyperparamètres du SVM, de la forêt et du boosting du stacking final ont été choisis **une fois sur tout le train**, avec les mêmes plis, puis gardés fixes dans la boucle externe. Seul le seuil est vraiment choisi à l'intérieur de chaque pli. Les scores de CV du stacking (0,855 à 0,857) sont donc légèrement optimistes.

**Notre réponse** : c'est exact, et c'est écrit dans le notebook (section 22.2) et le journal (D21). Pour **comparer** les modèles de base, la CV est entièrement imbriquée. L'optimisme mesuré pour une recherche d'hyperparamètres est de quelques millièmes (section 19), et il touche de la même façon les versions comparées. **Le test n'est pas concerné**, et c'est le chiffre que nous présentons. Ce biais explique une partie de l'écart entre la CV (0,857) et le test (0,818).
**Statut** : limite assumée et documentée.

### 2. Le test est petit, et les écarts entre modèles sur le test ne sont pas interprétables
**Critique** : 126 entreprises donnent un intervalle de confiance d'environ ± 0,06 sur la ROC-AUC. Le boosting et la logistique polynomiale font un peu mieux que le stacking sur le test, mais ces écarts ne veulent rien dire.

**Notre réponse** : d'accord. Les intervalles sont calculés par bootstrap sur les entreprises, et l'écart entre modèles par **bootstrap apparié**. Nous avons choisi le modèle en CV (5 plis, 560 entreprises) et utilisé le test seulement pour **confirmer l'ordre de grandeur**. Nous n'avons pas changé de modèle après avoir vu le test.
**Statut** : traité.

### 3. Le test a été regardé trois fois
**Critique** : une fois pour la partie 2, une fois pour la tâche multiclasse, une fois pour le modèle final. Chaque regard augmente le risque de sélection implicite.

**Notre réponse** : les trois regards sont **annoncés** dans le notebook, avec la règle « aucune décision après ». Le modèle final a été fixé en CV avant le second regard, et le résultat final (0,818) est même un peu **moins bon** que le premier (0,820) : rien n'indique que le test ait été « optimisé ».
**Statut** : traité, et transparent.

### 4. Les entreprises notées souvent pèsent plus que les autres
**Critique** : une entreprise notée 30 fois (plusieurs agences, plusieurs années) compte 30 fois plus qu'une entreprise notée une fois, à l'entraînement comme dans les métriques. Les scores mesurent la performance **par notation**, pas **par entreprise**.

**Notre réponse** : c'est un choix (D2) : une ligne est une décision de notation, ce que l'outil doit reproduire. Mais nous n'avons pas mesuré l'effet d'une **pondération par entreprise** (poids 1 / nombre de lignes) ni calculé les métriques **par entreprise**.
**Statut** : non traité, piste d'amélioration.

### 5. La performance annoncée est optimiste pour un usage futur
**Critique** : la CV et le test mélangent les années. La validation temporelle montre que, pour de **nouveaux émetteurs l'année suivante**, la ROC-AUC tombe à 0,76.

**Notre réponse** : c'est l'objet de la section 21.2, et nous le disons dans les conclusions : 0,818 vaut pour des entreprises inconnues **de la même période** ; pour noter de nouveaux émetteurs dans le futur, il faut s'attendre à moins, réentraîner chaque année et faire relire les alertes.
**Statut** : traité (mesuré et discuté).

### 6. Les comparaisons sur 5 plis ont peu de puissance statistique
**Critique** : avec 5 plis, compter les « plis gagnés » ne permet pas de conclure. Un test t corrigé pour la validation croisée (Nadeau et Bengio) serait plus rigoureux.

**Notre réponse** : nous ne prétendons pas qu'un modèle est significativement meilleur. Nous parlons d'avantages « petits mais réguliers » et nous rappelons que les écarts entre bons modèles sont du même ordre que la variabilité entre plis.
**Statut** : partiellement traité ; le test corrigé n'est pas fait.

## Remarques sur les résultats et leur interprétation

### 7. Le coût 3:1 est une hypothèse, pas une mesure
**Critique** : le seuil final dépend entièrement du rapport de coût entre une SG ratée et une fausse alerte. Rien dans les données ne justifie 3 plutôt que 2 ou 5.

**Notre réponse** : c'est vrai, et c'est pour ça que nous montrons la **sensibilité** du seuil au rapport de coût (section 18.4 : de 68 % de SG détectées pour 1:1 à 90 % pour 5:1). Le seuil est présenté comme un **réglage** de l'outil selon le profil de l'investisseur, pas comme une vérité.
**Statut** : traité.

### 8. Le calibrage des probabilités n'est pas vérifié
**Critique** : le modèle donne des « probabilités d'être SG », mais aucun diagramme de fiabilité ni score de Brier ne vérifie qu'une probabilité de 0,3 correspond bien à 30 % de SG.

**Notre réponse** : le seuil trouvé (0,21 à 0,23) est proche du seuil théorique 1 / (1 + 3) = 0,25, ce qui suggère un calibrage correct, mais ce n'est qu'un indice.
**Statut** : non traité, ajout simple possible.

### 9. Les courbes de dépendance partielle sont fragiles avec des variables corrélées
**Critique** : faire varier une marge en gardant les autres fixes crée des entreprises irréalistes. Les courbes ALE (*Accumulated Local Effects*) sont conçues pour ce cas.

**Notre réponse** : la limite est signalée dans la section 20.3, et l'effet contre-intuitif de l'EBITDA Margin est interprété avec prudence. L'importance par **famille** limite le problème pour la permutation, pas pour les courbes de dépendance.
**Statut** : limite signalée, ALE non faites.

### 10. Les conclusions sur la qualité des données reposent sur des suppositions
**Critique** : dire que les colonnes de cash-flow « mesurent probablement une variation annuelle » est une hypothèse. Les bilans identiques sous des CIK différents pourraient aussi être des filiales.

**Notre réponse** : nous l'écrivons comme une hypothèse, et la décision prise (ne rien construire à partir de ces colonnes ; regrouper les CIK concernés) est **prudente dans les deux cas**.
**Statut** : traité.

## Points forts relevés

- Le **data leakage** est identifié, chiffré (+14 à 28 points) et corrigé, y compris la fuite résiduelle par bilans identiques.
- La **démarche est traçable** : chaque décision a un constat chiffré, des alternatives et une justification (journal).
- Les **résultats négatifs** (nouvelles variables, SMOTE, optimisation) sont présentés comme tels et expliqués, au lieu d'être cachés.
- Le modèle final est jugé sur son **usage** (seuil, explications, fourchette de niveaux, validité dans le temps), pas seulement sur un score.

## Ce que nous ferions avec plus de temps

1. Pondérer les entreprises (point 4) et calculer les métriques par entreprise.
2. Ajouter un diagramme de fiabilité et un calibrage si nécessaire (point 8).
3. Rendre la CV du stacking entièrement imbriquée, avec un coût de calcul environ 3 fois plus élevé (point 1).
4. Ajouter des informations absentes des 16 ratios : historique sur plusieurs années, taille de l'entreprise, données de marché.

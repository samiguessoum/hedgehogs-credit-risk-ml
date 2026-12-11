# Critique du projet par deux LLM

Deux relectures : **Claude** (Anthropic), qui nous a aidés pendant le projet, puis **Codex** (OpenAI), qui ne l'avait jamais vu et apporte donc un regard indépendant (seconde partie).

## ★ À présenter : ce que disent les deux critiques

> **En une phrase** : deux LLM ont relu le projet, **Claude**, qui nous a aidés, puis **Codex**, qui ne l'avait jamais vu. Ils reconnaissent le même point fort, **le découpage par entreprise**, et les mêmes faiblesses : une CV du modèle final un peu optimiste, et des scores comptés par notation plutôt que par entreprise.
>
> **Pourquoi c'est important** : la relecture indépendante a trouvé de **vraies imprécisions** dans nos textes (cash-flow, SMOTE, taux d'apprentissage, le 0,88 de la validation dans le temps), que nous avons corrigées. Les autres remarques sont des **limites assumées**, avec la piste pour les lever.

#### À retenir

- **Point fort reconnu par les deux** : la fuite par répétition des bilans est démontrée, chiffrée (+14 à 19 points de ROC-AUC) et corrigée par le découpage par entreprise ; les décisions sont traçables dans le journal.
- **Faiblesses communes** : la CV du modèle final réutilise les plis qui ont servi aux réglages (score un peu optimiste, d'où le chiffre de référence sur le test, 0,818) ; une entreprise notée souvent pèse plus qu'une autre.
- **Apport propre de Codex** : le test a **orienté nos idées** (analyse de ses erreurs), et rien ne prouve que les comptes étaient publiés **avant** la notation (fuite temporelle possible dans le dataset). Nos résultats mesurent donc la capacité à reproduire les notes du fichier, pas une prévision.

---

# Partie 1 — Critique par Claude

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

- Le **data leakage** est identifié, chiffré (+14 à 19 points de ROC-AUC, jusqu'à 28 en PR-AUC) et corrigé, y compris la fuite résiduelle par bilans identiques.
- La **démarche est traçable** : chaque décision a un constat chiffré, des alternatives et une justification (journal).
- Les **résultats négatifs** (nouvelles variables, SMOTE, optimisation) sont présentés comme tels et expliqués, au lieu d'être cachés.
- Le modèle final est jugé sur son **usage** (seuil, explications, fourchette de niveaux, validité dans le temps), pas seulement sur un score.

## Ce que nous ferions avec plus de temps

1. Pondérer les entreprises (point 4) et calculer les métriques par entreprise.
2. Ajouter un diagramme de fiabilité et un calibrage si nécessaire (point 8).
3. Rendre la CV du stacking entièrement imbriquée, avec un coût de calcul environ 3 fois plus élevé (point 1).
4. Ajouter des informations absentes des 16 ratios : historique sur plusieurs années, taille de l'entreprise, données de marché.

---

# Partie 2 — Critique indépendante par Codex (OpenAI)

**Pourquoi une seconde critique.** Claude ayant contribué au projet, nous avons demandé à **Codex**, un modèle d'un autre éditeur qui n'avait jamais vu le travail, de le relire. Codex a lu le texte, le code et les sorties enregistrées des trois notebooks et le journal, **sans rien relancer ni modifier**, avec la consigne suivante :

> *« Tu es un enseignant-chercheur en apprentissage automatique qui évalue un projet étudiant. Tu n'as jamais vu ce projet. […] Critique les hypothèses bien documentées, les hypothèses fausses, les erreurs potentielles et les améliorations possibles, dans toutes les parties […]. Pour chaque remarque : la partie concernée, le problème, pourquoi c'est un problème, et ce qu'il faudrait faire. Classe-les de la plus grave à la moins grave. »*

**Son avis général.** Le découpage par groupes d'entreprises est « le résultat méthodologique le plus solide du projet ». En revanche, les chiffres finaux mesurent la reproduction de **notations historiques** d'entreprises absentes de l'entraînement, et la CV du modèle final ne réévalue pas toute la chaîne de sélection : ce que l'on peut promettre à un utilisateur doit en tenir compte.

Ses 15 remarques, de la plus grave à la moins grave, avec notre réponse :

| # | Critique de Codex (résumée) | Notre réponse | Statut |
|---|---|---|---|
| 1 | **CV du modèle final optimiste** : les réglages des modèles de base et le choix des nouvelles variables ont été faits sur les mêmes plis qui servent ensuite à annoncer 0,857 ; rien ne prouve que le biais ne fait que « quelques millièmes ». | D'accord, c'est notre remarque 1 de la partie 1, mais Codex a raison de dire que l'ampleur du biais n'est **pas mesurée**. Le chiffre de référence reste celui du test (0,818), plus bas, ce qui est cohérent avec cet optimisme. | Limite assumée ; ampleur non mesurée |
| 2 | **Le test a orienté la suite** : l'exploration supervisée porte sur toutes les données avant le découpage, et l'analyse des erreurs sur le test de la partie 2 a inspiré les centiles sectoriels et le travail sur le seuil. | Juste. Aucun modèle n'a été choisi sur le test, mais le diagnostic des erreurs sur le test a **orienté nos idées**. Le test n'est donc plus strictement indépendant. Il aurait fallu faire ce diagnostic en CV. | Reconnu, non corrigeable sans nouvelles données |
| 3 | **Fuite temporelle possible** : rien ne prouve que les comptes étaient publiés à la date de la notation. | Juste, et nous ne pouvons pas le vérifier : le dataset ne donne pas la date de publication des comptes. Nos résultats mesurent la capacité à **reproduire les catégories de notation** du fichier, pas une prévision de dégradation. | Limite du dataset, à mentionner |
| 4 | **Validation temporelle imparfaite** : les réglages viennent du train entier (années futures comprises) ; le 0,88 inclut des nouveaux émetteurs ; les résultats annuels vont de 0,67 à 0,85 ; la « dérive » n'est pas prouvée. | Juste sur les quatre points. **Textes corrigés** : le 0,88 est présenté comme « toutes les entreprises, en majorité déjà connues », la variabilité annuelle est donnée, et l'attribution à la crise est atténuée. Refaire les réglages à chaque date n'est pas fait. | Corrigé en partie |
| 5 | **Une notation = une entreprise** : 878 lignes sur 1 555 déclenchent une alerte ; on ignore le rappel si l'analyste traite une alerte par émetteur. | Même point que notre remarque 4 (partie 1). Le bootstrap par entreprise gère la dépendance, pas la pondération. | Non traité, piste |
| 6 | **Le gain d'usage vient surtout du seuil** : le même modèle passe de 61 % à 84 % de rappel en changeant de seuil ; en CV, le stacking final coûte un peu plus (0,375) que celui de la section 18 (0,354). | D'accord : c'est d'ailleurs notre message (« la partie 3 n'a pas rendu le modèle plus intelligent, elle l'a rendu plus utile »). Le −14 % compare au stacking de la partie 2 au seuil 0,5 ; le même modèle final au seuil 0,5 donne −13 %. Le choix du boosting aléatoire n'est **pas justifié par le coût**. | Reconnu |
| 7 | **Agence** : l'usage proposé (« comment S&P noterait ? ») n'est pas évalué sur de vraies lignes S&P ; le désaccord entre agences mélange des notes de dates différentes. | Juste. L'effet « toutes notées par S&P » montre la réaction du modèle, pas sa performance sur S&P. Le taux de désaccord (12 %) est une borne haute. | Non traité, piste |
| 8 | **Qualité des données** : les groupes étendus empêchent la fuite, mais les rattachements suspects restent dans les données. | Juste. Une analyse de sensibilité excluant les 178 lignes concernées serait simple. | Non traité, piste |
| 9 | **Hypothèses comptables présentées comme des diagnostics** : un bénéfice avec un cash-flow négatif est possible (hausse du besoin en fonds de roulement) ; un tiers de **toutes** les lignes est bénéficiaire et à cash-flow négatif, pas un tiers des lignes négatives. | Juste, et notre formulation était ambiguë. **Textes corrigés** dans les deux notebooks (bon dénominateur, « possible ponctuellement mais suspect à cette fréquence »). La décision prudente (ne rien construire sur ces colonnes) reste valable. | Corrigé |
| 10 | **Recherche aléatoire** : elle change à la fois l'espace, le nombre de paramètres et le budget ; la plage « optimale » 0,012-0,023 du taux d'apprentissage est contredite par des plis qui choisissent 0,07-0,08. | Juste. Ces plis choisissent un taux plus fort **avec peu d'arbres** (les deux vont par paires). **Texte corrigé** : on parle des meilleurs réglages explorés, pas d'un optimum unique. | Corrigé en partie |
| 11 | **Le « plafond des 16 ratios » est une extrapolation** : les courbes d'apprentissage ajoutent des lignes, pas forcément de nouvelles entreprises. | Bonne remarque. Il faudrait tracer les courbes par **nombre d'entreprises**. Nous gardons la conclusion comme une interprétation appuyée par plusieurs indices (courbes, variables, optimisation), pas comme une preuve. | Reconnu, formulation à nuancer |
| 12 | **Variables construites** : la variante D a été choisie après l'ablation sur les mêmes plis ; le seuil de 20 compte des lignes, pas des entreprises. | Juste. Le gain (0,825 → 0,832) est petit et légèrement optimiste. | Reconnu |
| 13 | **SMOTE** : interpolé après le one-hot (catégories fractionnaires) ; l'AUC du boosting baisse (0,847 → 0,842), ce qui contredit « la ROC-AUC ne change pas ». | Juste. **Textes corrigés** : « la ROC-AUC ne monte pas (identique, ou un peu plus basse pour le boosting) ». La conclusion (choisir le seuil explicitement) est inchangée. | Corrigé |
| 14 | **Interprétations au-delà des mesures** : GameStop et Cabot illustrent le modèle, ils ne prouvent pas la raison de la note ; les explications portent sur le stacking avant remplacement du boosting ; trois cas extrêmes seulement. | Juste. Ce sont des **illustrations**, et la méthode locale est simple (voir aussi notre réponse sur SHAP). | Reconnu |
| 15 | **Cohérence du rendu** : « 89 % à un niveau près » à comparer aux 75 % de la référence ; le pli 3 du modèle final diffère entre le notebook de présentation (seuil 0,284) et le notebook complet (0,194) ; D13 décrit encore l'ancien réglage du stacking. | Juste. La référence à 75 % est **ajoutée** dans la 3.5. L'écart du pli 3 vient de la réexécution du notebook de présentation (calcul aléatoire) ; **les résultats finaux sur le test sont identiques**. **D13 est marquée comme révisée** dans le journal. | Corrigé |

**Les trois points forts relevés par Codex** :
1. **La fuite par répétition est démontrée et corrigée**, y compris les jeux de ratios partagés entre CIK (groupes transitifs) ; l'effet du découpage naïf est chiffré à 13,7 points (forêt) et 19,0 points (KNN).
2. **Les précautions d'implémentation sont concrètes** : prétraitements dans les pipelines, arrêt anticipé désactivé, stacking hors pli par groupe, bootstrap groupé et apparié.
3. **Le journal et le cahier des échecs rendent les décisions vérifiables**, y compris nos propres erreurs (le réglage du stacking).

## Ce que les deux critiques nous apprennent

Les deux relectures convergent sur les mêmes faiblesses : **une CV du modèle final en partie optimiste, des scores pondérés par notation plutôt que par entreprise, et une évaluation qui ne vaut que pour la période étudiée**. Codex, plus indépendant, va plus loin sur deux points que Claude n'avait pas relevés : **l'usage du test pour orienter nos idées** et **le risque de fuite temporelle dans le dataset lui-même**. Il a aussi trouvé des **formulations trop fortes** (cash-flow, SMOTE, plage du taux d'apprentissage, 0,88) que nous avons corrigées. Le point fort reconnu par les deux est le même : **la méthode de découpage par entreprise et la traçabilité des décisions**.


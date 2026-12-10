# Rendu final — The Hedgehogs of Wall Street

**Prédire la qualité de crédit d'une entreprise (Investment Grade / Speculative Grade) à partir de ses ratios financiers**

Cours *Analyse de données et Apprentissage Automatique* — IMT Atlantique · Équipe : **Baptiste Gauthier**, **Sami Guessoum**

Ce dossier rassemble **les livrables demandés**, dans une version courte et prête pour la présentation. Le reste du dépôt garde le travail complet : le notebook détaillé `hedgehogs_credit_risk.ipynb` et le journal de bord `JOURNAL.md`, avec toutes les décisions, leurs justifications et les questions de soutenance.

## Contenu

| Fichier | Contenu | Ouvrir |
|---|---|---|
| `1_notebook_presentation.ipynb` | **Notebook principal, version présentation** : parties 1, 2 et 3, analyses essentielles, un « à retenir » par section. Mêmes code, graines et plis que le notebook complet : **mêmes chiffres**. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samiguessoum/hedgehogs-credit-risk-ml/blob/main/rendu_final/1_notebook_presentation.ipynb) |
| `2_ce_qui_n_a_pas_marche.ipynb` | **Ce qui n'a pas marché** : 12 pistes, erreurs ou limites, la plupart reproduites en code, avec la leçon tirée. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samiguessoum/hedgehogs-credit-risk-ml/blob/main/rendu_final/2_ce_qui_n_a_pas_marche.ipynb) |
| `3_critique_llm.md` | **Critique du projet par un LLM** : 10 remarques classées, notre réponse à chacune, ce qui reste à faire. | |
| `figures/` | Les figures clés, en PNG, pour les slides. | |
| `../hedgehogs_credit_risk.ipynb` | Notebook **complet** (22 sections) : toutes les analyses et interprétations détaillées. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samiguessoum/hedgehogs-credit-risk-ml/blob/main/hedgehogs_credit_risk.ipynb) |
| `../JOURNAL.md` | Journal de bord : constats chiffrés, décisions D1 à D21, alternatives écartées, questions probables à la soutenance. | |

Les notebooks sont enregistrés **avec leurs sorties** : pas besoin de les relancer pour les lire. Dans les deux notebooks du rendu, le **code est masqué** (double-cliquer sur le titre d'une cellule pour le voir) et les cellules marquées **★** sont celles présentées à l'oral. Pour les relancer, il suffit de les ouvrir dans Colab (rien à installer ; les données sont lues depuis ce dépôt). Durées sur Colab : environ 30 min pour le notebook de présentation, environ 5 min pour « ce qui n'a pas marché », environ 60 min pour le notebook complet.

## Résultats en bref

| | |
|---|---|
| **Données** | 7 805 notations (2010-2016), 686 entreprises, 16 ratios, 7 agences ; 65 % IG / 35 % SG |
| **Piège principal** | 89 % des lignes ont un jumeau (même bilan noté plusieurs fois). Un découpage aléatoire **surestimerait la performance de 14 à 28 points** → tous les découpages sont faits **par entreprise** |
| **Comparaison** (CV imbriquée 5 × 3, mêmes plis) | Stacking 0,855 · SVM 0,848 · forêt 0,843 · boosting 0,839 · KNN 0,831 · logistique polynomiale 0,829 · logistique 0,825 · Dummy 0,500 (ROC-AUC) |
| **Modèle final** | Stacking (logistique + nouvelles variables, SVM, forêt, boosting réglé par recherche aléatoire) + **seuil choisi selon le coût des erreurs** (SG ratée = 3 fausses alertes) |
| **Test** (126 entreprises jamais vues) | **ROC-AUC 0,818** [0,76 ; 0,87] · **84 % des SG détectées** · précision des alertes 52 % · coût des erreurs −14 % par rapport au seuil 0,5 |
| **Ce qui pèse dans la décision** | Endettement et marges, puis rentabilité, liquidité, secteur, agence |
| **5 niveaux de risque** | 89 % des prédictions à un niveau près (kappa pondéré 0,62) |
| **Dans le temps** | 0,88 pour suivre des entreprises connues, 0,76 pour de nouveaux émetteurs |
| **Limite principale** | Tous les modèles plafonnent vers 0,82-0,86 : la limite vient des **16 ratios d'une seule année** (pas de taille, d'historique ni de données de marché) |

## Conformité aux consignes du sujet

| Consigne | Où (notebook de présentation) | Détail (notebook complet) |
|---|---|---|
| Description du projet, source, travaux existants | En-tête | Section 0 |
| Exploration : métadonnées, valeurs manquantes, distributions et extrêmes, cible, corrélations, PCA, anomalies, clustering | Partie 1 (1.1 à 1.7) | Sections 3 à 10 |
| Feature engineering | 3.1 | Section 17 |
| Validation croisée imbriquée, même nombre de plis pour tous les modèles | 2.1, 2.3, 2.4 | Sections 11.3, 12, 13 |
| Courbes d'apprentissage | 2.6 | Section 14.2 |
| Mêmes métriques pour tous les modèles, sur les mêmes graphiques | 2.5 | Section 14.1 |
| Évaluation finale sur un test jamais vu (sur-apprentissage / généralisation) | 2.7, 3.7 | Sections 15, 22 |
| Sur / sous-échantillonnage uniquement sur le train | 3.2 (SMOTE et pondération dans le `fit`) | Section 18.2 |
| Pas de modèle linéaire non régularisé, pas d'arbre seul | 2.3, 2.4 (L1/L2, polynomial régularisé, ensembles d'arbres) | Sections 12, 13 |
| Versions polynomiales des modèles linéaires | 2.3 | Section 12.5 |
| Modèles réentraînés sur tout le train | 2.7, 3.7 | Sections 13.3, 15, 22 |
| Ensembles avancés (boosting, stacking) | 2.4 | Section 13 |
| Optimisation de plusieurs hyperparamètres significatifs | 3.3 (6 hyperparamètres sur des intervalles) | Section 19 |
| Graphes en coordonnées parallèles | 3.3 | Section 19 |
| Notebook séparé « ce qui n'a pas marché » | `2_ce_qui_n_a_pas_marche.ipynb` | — |
| Critique du travail par un LLM (recommandé) | `3_critique_llm.md` | — |

## Les choix de méthode à connaître

1. **Découpage par groupes d'entreprises** (y compris les entreprises qui partagent des bilans identiques), pour le test comme pour la validation croisée.
2. **Test mis sous clé** : regardé une fois pour les modèles de la partie 2, une fois pour la tâche multiclasse, une dernière fois pour le modèle final. Aucune décision prise après.
3. **Tout le prétraitement dans des pipelines**, appris dans chaque pli ; le prétraitement des ratios est un hyperparamètre.
4. **Classe positive = SG** ; métriques orientées *screening* (ROC-AUC, PR-AUC, rappel SG) ; incertitude du test mesurée par **bootstrap sur les entreprises**.
5. **Seuil de décision** choisi selon un coût explicite, en CV imbriquée, et réglable selon le profil de l'investisseur.

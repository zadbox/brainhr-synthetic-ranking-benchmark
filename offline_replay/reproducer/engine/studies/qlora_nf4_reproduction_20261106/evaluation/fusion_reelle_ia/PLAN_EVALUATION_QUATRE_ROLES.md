# Évaluation exploratoire du corpus synthétique et réel annoté par IA

Le corpus conserve les 6 000 conversations synthétiques et leurs anciens splits. La source `reel_ia` ajoute des CV désidentifiés, annotés directement par un modèle de langage, et quatre instantanés structurés d'offres du produit. Les annonces originales et les candidatures CV–offre observées ne sont pas établies. Les associations sont construites par une règle lexicale figée, dans des familles d'offres et des groupes de CV séparés entre splits. Les extractions Llama locales, refusées après une revue sémantique de 13 références sur 13, restent hors entraînement.

## Contrats et références

Les sources synthétiques gardent le contrat 1.2 et leurs réponses. Le contrat réel 1.3 conserve les années seules, expressions partielles et dates inconnues, sans inventer de mois. Une durée ou un total non calculable est nul. `temporal_analysis_complete=false` signifie que les anomalies temporelles n'ont pas pu être entièrement calculées; une liste vide ne démontre alors pas l'absence d'anomalies.

MH et NH mesurent la documentation de critères explicites dans le JSON du CV. Un résultat négatif signifie « non documenté », pas « compétence absente ». Le score Rerank réel est une appréciation faible d'un enseignant IA, distincte de l'oracle déterministe V4.4. Aucune référence réelle n'est une annotation humaine indépendante, un résultat de recrutement ou une preuve de performance scientifique.

## Séparation et gel

Les affectations des groupes de CV aux splits et aux voies Extract/matching sont déterministes, indépendantes des étiquettes; elles ont été enregistrées après le début des premiers brouillons, avant la construction des cibles matching. Un groupe réel ne fournit pas simultanément une cible Extract et une entrée matching. La clôture exige les contrôles d'identifiants, de contenus identiques/proches et d'inclusion, ainsi que l'absence d'une réponse Extract du test dans les entrées matching du test.

Les 325 lignes synthétiques du test sont du développement déjà audité; 75 Vision ont déjà servi au pilote A. Les données réelles servent aussi au développement de cette chaîne d'annotation. Aucun test confirmatoire indépendant n'est réservé. Les échecs V4.3 D8/D9 et les décisions D10/Holm9 postérieures restent dans l'historique; cette fusion ne les réhabilite pas.

`CORPUS_FIGE.json` lie les octets locaux des trois splits et des entrées test, et `GEL_SHA256.txt` lie code, contrats, plan et manifeste avant toute prédiction étudiante. Les réponses du test et leurs empreintes restent locales. Le pod reçoit seulement train/validation, scellement et entrées test sans réponse. Les empreintes de fragments du test proviennent uniquement de ses entrées.

## Mesures

Résultats séparés par source et rôle; aucun score commun aux sources. JSON strict, schéma et fin de génération sont contrôlés; une sortie invalide ou tronquée reste au dénominateur et échoue. Les métriques historiques par rôle sont conservées : F1 des feuilles Extract (`f1_feuilles`), exactitude phi MH (`exactitude_phi`), exactitude n_gaps NH (`exactitude_n_gaps`) et erreur absolue r Rerank (`erreur_absolue_moyenne_r`), avec diagnostics de contenu, de preuves et de classement. Pour le réel, les feuilles nulles et chaînes vides représentant un fait inconnu sont exclues du F1 des faits connus; la conformité complète conserve l'exigence des champs de dates/précision et la couverture des chronologies est rapportée séparément.

Comparer base NF4 et adaptateur sur les mêmes invites, paramètres de génération et ordres. Bootstrap apparié de 10 000 tirages, graine 20261109, niveau 0,95, unité composante connexe CV/candidat/offre. Aucun intervalle de confiance n'est estimé avec moins de deux composantes. Le petit nombre d'offres réelles, notamment une famille par split de validation/test, limite fortement l'inférence. Les intervalles sont exploratoires, sans conclusion confirmatoire.

Les témoins sont ajustés sur le train de la même source uniquement. Majorité, tout-satisfait et lexical pour MH/NH; constantes, lexical, nombre de compétences et longueur du CV pour Rerank. Le témoin `r_longueur_cv` ajuste par moindres carrés une droite entre le nombre de caractères des feuilles scalaires du CV_JSON et r, sur les seules lignes Rerank du train de cette source, puis borne la prédiction entre 0 et 1. Il mesure un éventuel raccourci de longueur. Le témoin par types techniques ne crée pas de types absents des offres; sa valeur peut donc être nulle sur une source non typée. Pour les critères réels de type non déterminé, le témoin lexical exige au moins la moitié des mots de contenu explicites (normalisation et liste d'exclusions figées dans le code), sans créer de synonymes. Extract est comparé à la base. Les résultats réels quantifient l'accord avec l'enseignant IA; seule une annotation humaine indépendante ultérieure pourra mesurer un accord humain.

## Sélection et limites opérationnelles

L'adaptateur final de trois époques est retenu; en cas d'arrêt gardé, le dernier checkpoint valide est signalé comme partiel. Aucun choix d'adaptateur, de seuil ou de corpus à partir du test étudiant. Les exemples dépassant les limites de longueur sont exclus avant gel, sans troncature; leurs groupes et motifs sont consignés. Le budget est recalculé sur les jetons exacts retenus et sur les seules invites du test, avec bornes d'arrêt et rapatriement. Aucun résultat d'entraînement n'est présumé par ce plan.

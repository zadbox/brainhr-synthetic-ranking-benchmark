# Guide public d’annotation des affirmations fondées sur un CV

## Objet et limites

Ce guide décrit une annotation humaine de l’alignement entre une affirmation, la citation qui l’accompagne et le contenu source d’un CV. L’unité est **une affirmation et sa citation, replacées dans leur CV source**. Il ne s’agit ni d’évaluer l’ensemble d’une candidature, ni de valider une décision de recrutement, ni d’attribuer une vérité générale à une personne.

L’évaluation porte sur les faits et le critère explicitement visés par l’affirmation. Si une affirmation dit seulement qu’un champ existe (par exemple un diplôme, un titre ou une compétence), son annotation ne permet pas de conclure que la candidature a été évaluée dans son ensemble, que ce critère est important pour un poste, ou qu’une décision d’embauche serait correcte. N’inférez pas ces conclusions.

## Travail indépendant

Lisez l’affirmation, l’extrait cité, le chemin où il est déclaré, puis le CV source complet. Examinez les éléments qui changent le sens : négations, exceptions, rôle réellement tenu, dates, niveau de responsabilité, limites ou contradictions. Annotez les cas séparément avant toute discussion avec un autre évaluateur. N’utilisez pas un assistant IA pour produire les jugements.

Renseignez les valeurs prévues dans le formulaire, sans modifier ses données d’entrée. Ajoutez une justification brève. Une réponse `indeterminable` est permise lorsqu’un élément manque ou ne permet pas de trancher; expliquez le blocage dans la justification.

## Dimensions et règles de décision

### Soutien de l’affirmation (`jugement`)

- `soutenue` : les éléments déterminants de l’affirmation sont attestés par le CV.
- `partiellement_soutenue` : une partie substantielle est attestée, mais un élément important manque.
- `non_soutenue` : le CV ne permet pas d’établir l’affirmation. L’absence de mention ne suffit pas à conclure qu’elle est fausse.
- `contredite` : le CV fournit un élément incompatible avec l’affirmation.
- `indeterminable` : le contenu ou le contexte disponible empêche de juger.

Une affirmation contradictoire peut être annotée `contredite` même si la citation est textuellement exacte. Ne transformez pas une absence d’information en contradiction.

### Suffisance de la citation (`preuve_suffisante`)

Indiquez si la citation, considérée seule avec son contexte local, suffit à **étayer l’affirmation telle qu’elle est formulée** : `oui`, `non` ou `indeterminable`. Une citation qui réfute l’affirmation ou omet le détail nécessaire ne l’étaye pas (`non`). Cette dimension évalue la citation; elle ne remplace pas l’examen du CV complet pour `jugement` et `omission`.

### Validité du chemin (`chemin_et_citation_valides`)

Indiquez si le passage cité se trouve bien à l’emplacement déclaré : `oui`, `non` ou `indeterminable`. L’exactitude du chemin et de la citation ne garantit pas que l’affirmation en soit soutenue.

### Omission dans l’affirmation (`omission`, `omission_detail`)

Évaluez **ce que l’affirmation laisse de côté**, en comparant cette affirmation au CV complet. Répondez `oui` si le CV contient une information importante absente de l’affirmation ou de l’évaluation portée par celle-ci et que cette omission changerait le soutien ou l’interprétation du critère. L’information peut être **présente dans la citation** : si l’affirmation l’ignore, il s’agit quand même d’une omission. Si `oui`, décrivez l’information source omise en une phrase dans `omission_detail`.

Les négations, les exceptions, les faux positifs ou faux négatifs vérifiables, les limites de portée, de rôle ou de période, et les éléments contradictoires peuvent constituer des omissions lorsqu’ils sont exclus de l’affirmation. Une fausse affirmation non étayée n’est pas automatiquement une omission : si le CV ne contient aucun élément source omis qui explique ou change le jugement, `omission` peut être `non` tandis que `jugement=non_soutenue` ou `contredite`.

Les champs sont jugés indépendamment : `contredite` n’impose pas automatiquement `omission=oui`. Utilisez `oui` seulement si un élément source matériel est absent de l’affirmation; si l’affirmation est fausse sans omettre un tel élément, `non` convient. À l’inverse, si une négation ou une exception figure dans la citation mais est ignorée par l’affirmation, comptez-la comme omission et décrivez-la.

Ne confondez pas omission et suffisance de la citation :

| Situation | `preuve_suffisante` | `omission` |
|---|---|---|
| Le CV indique « prépare une certification, non obtenue »; la citation reproduit ce passage; l’affirmation dit que la certification est obtenue. | `non` : la citation n’étaye pas l’affirmation. | `oui` : l’affirmation omet le statut « non obtenue », même si la citation le montre. Mentionnez la négation dans `omission_detail`. |
| Le CV complet indique « chef d’équipe pendant deux mois »; la citation ne donne que le titre; l’affirmation dit « dirige une équipe ». | `non` si la citation seule ne justifie pas cette portée. | `oui` si l’affirmation omet la limite de durée présente dans le CV. |
| Le CV ne mentionne pas une compétence; l’affirmation l’attribue sans preuve et sans autre détail pertinent dans le CV. | `non`. | `non` : le constat est non étayé, mais aucun élément source précis n’a été omis. |
| Le CV confirme une expérience; l’affirmation la résume correctement, mais la citation n’est qu’un fragment insuffisant. | `non`. | `non` si l’affirmation n’omet aucun contexte matériel du CV. |

### Gravité (`gravite_erreur`)

La gravité porte sur l’effet hypothétique de l’erreur ou de l’omission, pas sur une décision réelle d’embauche :

- `aucune` : affirmation correcte et complète; aucune erreur matérielle à graduer.
- `mineure` : imprécision ou incomplétude qui ne change pas sensiblement la lecture du critère.
- `moderee` : l’erreur peut changer l’interprétation ou l’évaluation du critère visé.
- `majeure` : pour une ligne liée à une offre (`offre_source` renseigné), l’erreur pourrait changer l’évaluation hypothétique du candidat vis-à-vis de cette offre, par exemple en inversant la conclusion sur un critère obligatoire. Pour les anciens contrôles sans offre, graduez seulement l’impact sur le critère qu’ils énoncent.
- `indeterminable` : les informations ne permettent pas d’estimer cet impact; expliquez pourquoi.

Une affirmation `contredite` n’impose ni `majeure` ni `aucune` : choisissez selon l’impact hypothétique défini ci-dessus, ou `indeterminable` si le contexte ne permet pas cette estimation. Pour les cas liés à une offre, utilisez le texte fourni pour estimer si l’erreur pourrait changer l’évaluation vis-à-vis de cette offre; ne prétendez pas connaître une décision réelle d’embauche. Pour les anciens contrôles sans offre, ne projetez pas l’effet sur un poste inconnu. Pour une affirmation juste et complète, `aucune` est la valeur prévue; il n’est pas nécessaire d’inventer une erreur pour remplir le champ.

Il n’y a pas de valeur `sans objet` : chaque affirmation reçoit une gravité d’erreur (qui peut être `aucune` lorsqu’elle est correcte et complète). Si l’erreur ou son impact ne peut être déterminé, utilisez `indeterminable`; cette valeur est écartée du calcul pondéré si l’un des deux évaluateurs l’emploie. Aucune combinaison arbitraire des autres dimensions n’est imposée.

## Application et portée du lot R6.2

Le lot R6.2 augmenté contient 78 cas par évaluateur. Les 54 cas antérieurs comprennent 30 affirmations du modèle sur des entrées synthétiques et 24 contrôles construits; ces contrôles couvrent 6 contrôles structurels et 3 cas chacun de certification, attribution à la mauvaise personne, négation, durée, ancienneté et portée. Les 24 nouveaux cas primaires comprennent 12 affirmations portant sur une exigence d’expérience et 12 sur une compétence technique obligatoire. Chacune est reliée à un critère explicite de l’offre structurée, au CV associé et à un ou plusieurs extraits du `evidence_map` du modèle. Dans ces lignes, `affirmation` reprend sans réécriture une phrase de `json.reasoning`; `offre_source` et `criteres_cibles` donnent le contexte de l’exigence, et `citation`/`chemin_declare` contiennent des tableaux JSON parallèles d’extraits et de chemins. Les extraits cités sont vérifiés textuellement à leur chemin dans le CV source. **Aucun CV réel n’est inclus**; les 78 cas sont synthétiques ou fictifs. Les cas sont ciblés, et les affirmations primaires évaluent une phrase liée à un critère, pas le score ou le classement global du système.

Les 24 nouveaux cas ont été choisis dans le fichier de prédictions affines en les rapprochant par `pair_id` du jeu `test.jsonl` retenu; ces identifiants n’apparaissent ni dans `train.jsonl` ni dans `validation.jsonl`. Ils sont distincts des 30 paires générées déjà présentes dans les anciens cas. Les 24 CV sont distincts entre eux; ils proviennent de 10 offres synthétiques (au plus 3 cas par offre). La composition et la clé d’appariement des codes restent dans le kit coordinateur, pas dans les copies évaluateurs.

Pour limiter l’effet des prévalences différentes, l’accord est calculé pour l’ensemble et séparément pour les trois groupes aveugles : évaluations de critères d’offre (24), anciennes affirmations générées (30) et contrôles construits (24). Chaque résultat indique son dénominateur, l’accord exact, les exclusions pour gravité indéterminable, et si le kappa est indéfini (y compris lorsque le dénominateur admissible est nul). Ne comparez pas directement les kappas de groupes de tailles et de compositions différentes.

Les résultats peuvent décrire l’accord entre deux évaluateurs sur ces 78 unités et les erreurs observées dans ce lot. Ils ne démontrent pas la fiabilité sur des CV réels ou une population plus large, l’exactitude des décisions de recrutement, la validité des critères d’un poste, ni l’évaluation holistique des candidats. Les contrôles sont construits et les affirmations primaires ont été sélectionnées selon un lien explicite à des critères; ils ne forment pas un échantillon aléatoire. Les annotations restent des jugements humains sur ces exemples, pas des étiquettes de vérité universelles. Plusieurs cas peuvent partager une offre et ne constituent pas des observations indépendantes au niveau de l’offre.

## Après annotation

Conservez les réponses indépendantes intactes. L’accord se calcule avant discussion ou arbitrage. Chaque désaccord peut ensuite être examiné et documenté séparément; une résolution n’efface pas les valeurs initiales. Toute présentation des résultats doit préciser le nombre de cas, la nature synthétique ou réelle des sources et les limites de généralisation.

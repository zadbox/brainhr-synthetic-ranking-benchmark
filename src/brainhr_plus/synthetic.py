"""Fictional recruitment corpus with ground truth independent of the pipeline.

Each candidate is sampled from hidden facts (skill depth, years, progression, achievements).
Relevance comes from those facts through simulated recruiters, never from the CV text or
from any system output. The CV text is rendered afterwards, so systems must recover the facts.

Findings on this corpus measure behaviour under its assumptions; they do not predict behaviour
on real recruitment data. ``TRUTH_MODELS`` exists to expose how far conclusions depend on what
the simulated recruiters are assumed to value.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

SEEN_DOMAINS = ("software", "data", "finance", "marketing", "logistics")
HELD_OUT_DOMAINS = ("healthcare", "administrative")

TRUTH_MODELS = {
    "balanced": {"depth": 0.40, "nice": 0.15, "years": 0.20, "progression": 0.15, "achievement": 0.10},
    "skills_first": {"depth": 0.55, "nice": 0.25, "years": 0.10, "progression": 0.05, "achievement": 0.05},
    "seniority_first": {"depth": 0.25, "nice": 0.05, "years": 0.35, "progression": 0.25, "achievement": 0.10},
}
RATING_THRESHOLDS = (0.25, 0.45, 0.60, 0.75)
ANNOTATOR_NOISE = 0.06

DOMAINS: dict[str, dict[str, Any]] = {
    "software": {
        "roles": ["Backend Developer", "Software Engineer", "DevOps Engineer", "Platform Engineer"],
        "skills": {
            "Python": ["Python 3"], "Kubernetes": ["K8s", "orchestration de conteneurs"], "PostgreSQL": ["Postgres"],
            "Docker": ["conteneurisation Docker"], "REST APIs": ["API REST", "services HTTP"], "Terraform": ["infrastructure as code"],
            "Java": ["Java 17"], "CI/CD": ["intégration continue"], "Kafka": ["Apache Kafka", "streaming d'événements"], "Go": ["Golang"],
        },
        "contexts": ["une plateforme de paiement", "an e-commerce backend", "un service de réservation", "a logistics API"],
        "metrics": ["la latence", "deployment time", "le taux d'incidents", "infrastructure cost"],
    },
    "data": {
        "roles": ["Data Scientist", "Data Engineer", "ML Engineer", "Data Analyst"],
        "skills": {
            "Machine Learning": ["apprentissage automatique", "ML"], "SQL": ["requêtes SQL"], "Spark": ["Apache Spark", "traitement distribué"],
            "Python": ["Python 3"], "Airflow": ["Apache Airflow", "orchestration de pipelines"], "Tableau": ["tableaux de bord Tableau"],
            "Statistics": ["statistiques", "analyse statistique"], "dbt": ["modélisation dbt"], "PyTorch": ["deep learning PyTorch"], "A/B testing": ["tests A/B"],
        },
        "contexts": ["un modèle de churn", "a demand forecasting pipeline", "un entrepôt de données", "a recommendation engine"],
        "metrics": ["le temps de traitement", "forecast error", "le coût de calcul", "reporting delay"],
    },
    "finance": {
        "roles": ["Financial Analyst", "Treasury Analyst", "Accountant", "Financial Controller"],
        "skills": {
            "IFRS": ["normes IFRS", "normes comptables internationales"], "Financial modeling": ["modélisation financière"], "Excel": ["Microsoft Excel"],
            "SAP": ["SAP FI"], "Budgeting": ["élaboration budgétaire"], "Consolidation": ["consolidation des comptes"],
            "Treasury": ["gestion de trésorerie"], "Audit": ["audit interne"], "Power BI": ["reporting Power BI"], "Forecasting": ["prévisions financières"],
        },
        "contexts": ["la clôture mensuelle", "a group consolidation", "le budget annuel", "a treasury optimisation"],
        "metrics": ["le délai de clôture", "reporting errors", "le coût de financement", "forecast variance"],
    },
    "marketing": {
        "roles": ["Marketing Manager", "Growth Analyst", "Content Strategist", "CRM Manager"],
        "skills": {
            "SEO": ["référencement naturel"], "Google Analytics": ["GA4"], "CRM": ["gestion de la relation client"], "Copywriting": ["rédaction publicitaire"],
            "Paid media": ["campagnes payantes"], "Salesforce": ["Salesforce Marketing Cloud"], "Segmentation": ["segmentation client"],
            "Email marketing": ["campagnes e-mail"], "Branding": ["image de marque"], "Market research": ["études de marché"],
        },
        "contexts": ["une campagne de lancement", "a retention programme", "un site e-commerce", "a brand repositioning"],
        "metrics": ["le coût d'acquisition", "churn", "le taux de conversion", "bounce rate"],
    },
    "logistics": {
        "roles": ["Supply Chain Analyst", "Logistics Coordinator", "Procurement Officer", "Warehouse Manager"],
        "skills": {
            "WMS": ["système de gestion d'entrepôt"], "Procurement": ["achats"], "Inventory management": ["gestion des stocks"], "S&OP": ["plan industriel et commercial"],
            "Lean": ["amélioration continue Lean"], "Transport planning": ["planification du transport"], "Customs": ["procédures douanières"],
            "SAP MM": ["module SAP MM"], "Demand planning": ["prévision de la demande"], "Incoterms": ["règles Incoterms"],
        },
        "contexts": ["un entrepôt régional", "an import flow", "un réseau de distribution", "a supplier panel"],
        "metrics": ["les ruptures de stock", "lead time", "le coût de transport", "picking errors"],
    },
    "healthcare": {
        "roles": ["Nurse Coordinator", "Clinical Research Associate", "Hospital Pharmacist", "Medical Lab Technician"],
        "skills": {
            "Patient care": ["soins aux patients"], "Clinical trials": ["essais cliniques"], "GCP": ["bonnes pratiques cliniques"], "Pharmacovigilance": ["vigilance médicamenteuse"],
            "Electronic health records": ["dossier patient informatisé"], "Triage": ["tri des urgences"], "Infection control": ["hygiène hospitalière"],
            "Medication management": ["circuit du médicament"], "Laboratory QA": ["assurance qualité laboratoire"], "Regulatory submissions": ["dossiers réglementaires"],
        },
        "contexts": ["un service de cardiologie", "a phase III study", "une pharmacie hospitalière", "a regional laboratory"],
        "metrics": ["les erreurs de dispensation", "patient waiting time", "les délais d'analyse", "protocol deviations"],
    },
    "administrative": {
        "roles": ["Office Manager", "Executive Assistant", "Administrative Officer", "HR Administrator"],
        "skills": {
            "Office management": ["gestion de bureau"], "Calendar management": ["gestion d'agendas"], "Payroll": ["paie"], "Records management": ["archivage documentaire"],
            "Procurement requests": ["demandes d'achat"], "Meeting minutes": ["comptes rendus de réunion"], "Travel booking": ["organisation des déplacements"],
            "Invoice processing": ["traitement des factures"], "Onboarding": ["intégration des nouveaux salariés"], "Microsoft Office": ["suite Office"],
        },
        "contexts": ["un siège régional", "a multi-site office", "une direction générale", "a public agency"],
        "metrics": ["les délais de traitement", "invoice errors", "le temps de réponse", "scheduling conflicts"],
    },
}

DEEP_FR = ["Conçu et déployé {skill} pour {context}, réduisant {metric} de {n}%", "Pilotage de {skill} sur {context} avec une baisse de {metric} de {n}%", "Mise en place de {skill} pour {context} : {metric} réduit de {n}%"]
DEEP_EN = ["Designed and delivered {skill} for {context}, cutting {metric} by {n}%", "Led {skill} on {context}, lowering {metric} by {n}%", "Owned {skill} for {context} and reduced {metric} by {n}%"]
SHALLOW_FR = ["Participation à des tâches utilisant {skill}", "Découverte de {skill} sur des sujets internes", "Support occasionnel autour de {skill}"]
SHALLOW_EN = ["Assisted on tasks involving {skill}", "Some exposure to {skill} on internal topics", "Occasional support around {skill}"]
FILLER = ["Rédaction de la documentation d'équipe", "Attended weekly team meetings", "Suivi des demandes internes", "Prepared status updates for the team", "Coordination avec les parties prenantes"]
SOFT = ["communication", "leadership", "travail en équipe", "problem solving", "autonomie", "rigueur", "mentoring", "négociation"]
DEGREES = [("Licence", 3), ("Master", 5), ("Diplôme d'ingénieur", 5), ("Bachelor", 3), ("MBA", 5), ("Doctorat", 8)]
COMPANY_A = ["Atlas", "Norvia", "Kelvio", "Sorena", "Meridia", "Ostrale", "Vantis", "Corvane", "Lumera", "Tessal", "Brevia", "Quanto"]
COMPANY_B = ["Holdings", "Systems", "Group", "Conseil", "Partners", "Services"]
FIRST = ["Yasmine", "Karim", "Claire", "Marc", "Salma", "Omar", "Julie", "Hugo", "Nadia", "Youssef", "Emma", "Tarik", "Lina", "Paul", "Sara", "Mehdi", "Alice", "Rayan", "Ines", "Thomas"]
LAST = ["Zerouali", "Martin", "Bennani", "Dubois", "Haddad", "Lefèvre", "Tazi", "Moreau", "Chraibi", "Laurent", "Fassi", "Girard", "Amrani", "Roux", "Idrissi", "Perrin"]
SCHOOLS = ["Université de Rivemont", "École Supérieure de Valmont", "Institut de Sainte-Aure", "Université d'Ostrava-Sud", "Faculté de Belcourt", "Institut Polytechnique de Mirande"]

ARCHETYPES = {
    "expert": 0.10, "solid": 0.18, "undersold": 0.08, "stuffer": 0.14, "junior": 0.14, "adjacent": 0.20, "off_domain": 0.16,
}
TRAIN_TEMPLATES = (0, 1, 2, 3)
EVAL_TEMPLATES = (4, 5, 6, 7)


@dataclass
class Facts:
    """Hidden truth about one candidate for one offer. Pipelines never see this."""

    archetype: str
    depth_by_skill: dict[str, float]
    years: float
    progression: float
    achievement: float
    must_have_met: bool
    years_met: bool


def utility(facts: Facts, offer: dict[str, Any], weights: dict[str, float]) -> float:
    must = offer["must_have"]
    nice = offer["nice_to_have"]
    depth = sum(facts.depth_by_skill.get(item, 0.0) for item in must) / max(1, len(must))
    nice_value = sum(1 for item in nice if facts.depth_by_skill.get(item, 0.0) > 0) / max(1, len(nice))
    years_fit = min(1.0, facts.years / (offer["min_years"] + 4))
    value = (
        weights["depth"] * depth
        + weights["nice"] * nice_value
        + weights["years"] * years_fit
        + weights["progression"] * facts.progression
        + weights["achievement"] * facts.achievement
    )
    return value if facts.must_have_met and facts.years_met else 0.45 * value


def rating(value: float) -> int:
    return sum(1 for threshold in RATING_THRESHOLDS if value >= threshold)


def _format_month(year: int, month: int, style: int) -> str:
    fr = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]
    en = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    if style == 0:
        return f"{year}-{month:02d}"
    if style == 1:
        return f"{month:02d}/{year}"
    if style == 2:
        return f"{fr[month - 1]} {year}"
    return f"{en[month - 1]} {year}"


def _company(rng: random.Random) -> str:
    return f"{rng.choice(COMPANY_A)} {rng.choice(COMPANY_B)}"


def _mission(rng: random.Random, skill_text: str, deep: bool, domain: str, language: str) -> str:
    bank = (DEEP_FR if language == "fr" else DEEP_EN) if deep else (SHALLOW_FR if language == "fr" else SHALLOW_EN)
    info = DOMAINS[domain]
    return rng.choice(bank).format(skill=skill_text, context=rng.choice(info["contexts"]), metric=rng.choice(info["metrics"]), n=rng.randint(8, 45))


def make_offer(offer_id: str, domain: str, rng: random.Random) -> dict[str, Any]:
    info = DOMAINS[domain]
    role = rng.choice(info["roles"])
    skills = list(info["skills"])
    rng.shuffle(skills)
    must = skills[: rng.randint(2, 3)]
    nice = skills[len(must) : len(must) + rng.randint(3, 4)]
    min_years = rng.choice([2, 3, 4, 5])
    return {
        "offer_id": offer_id,
        "domain": domain,
        "title": role,
        "must_have": must,
        "nice_to_have": nice,
        "min_years": min_years,
        "experience_criteria": [role],
        "sections": {
            "tech": ", ".join(must + nice),
            "exp": f"{role} with at least {min_years} years of experience delivering {must[0]} and {must[-1]}. Vous interviendrez sur {rng.choice(info['contexts'])}.",
            "formation": "Bac+5 or equivalent",
            "transversal": ", ".join(rng.sample(SOFT, 3)),
            "languages": "French, English",
            "certifications": "",
        },
    }


def _skill_wording(rng: random.Random, skill: str, domain: str, use_alias: bool) -> str:
    aliases = DOMAINS[domain]["skills"].get(skill, [])
    return rng.choice(aliases) if use_alias and aliases else skill


def make_candidate(candidate_id: str, offer: dict[str, Any], archetype: str, rng: random.Random, template_ids: tuple[int, ...]) -> dict[str, Any]:
    domain = offer["domain"]
    info = DOMAINS[domain]
    language = rng.choice(["fr", "en"])
    must, nice = offer["must_have"], offer["nice_to_have"]
    all_skills = list(info["skills"])
    depth: dict[str, float] = {}
    listed: list[str] = []
    use_alias = False
    cv_domain = domain
    min_years = offer["min_years"]
    title = offer["title"]

    if archetype == "expert":
        depth = {skill: 1.0 for skill in must}
        depth.update({skill: 1.0 for skill in nice if rng.random() < 0.8})
        years, progression, achievement = rng.uniform(min_years + 2, min_years + 8), 1.0, rng.uniform(0.7, 1.0)
        listed = list(depth)
    elif archetype == "solid":
        depth = {skill: rng.choice([1.0, 0.6]) for skill in must}
        depth.update({skill: rng.choice([0.6, 1.0]) for skill in nice if rng.random() < 0.5})
        years, progression, achievement = rng.uniform(min_years, min_years + 4), rng.choice([0.5, 1.0]), rng.uniform(0.3, 0.7)
        listed = list(depth)
    elif archetype == "undersold":
        depth = {skill: 1.0 for skill in must}
        depth.update({skill: 1.0 for skill in nice if rng.random() < 0.5})
        years, progression, achievement = rng.uniform(min_years + 1, min_years + 6), 1.0, rng.uniform(0.6, 1.0)
        use_alias = True
        listed = []
    elif archetype == "stuffer":
        listed = list(dict.fromkeys(must + nice + rng.sample(all_skills, 4)))
        depth = {skill: 0.35 for skill in listed}
        years, progression, achievement = rng.uniform(min_years, min_years + 3), 0.0, rng.uniform(0.0, 0.2)
    elif archetype == "junior":
        depth = {skill: rng.choice([0.35, 0.6]) for skill in must}
        depth.update({skill: 0.6 for skill in nice if rng.random() < 0.3})
        years, progression, achievement = rng.uniform(0.3, max(0.6, min_years - 0.8)), 0.5, rng.uniform(0.1, 0.4)
        listed = list(depth)
    elif archetype == "adjacent":
        kept = rng.sample(must, max(1, len(must) - 1))
        depth = {skill: rng.choice([0.6, 1.0]) for skill in kept}
        others = [skill for skill in all_skills if skill not in must]
        depth.update({skill: rng.choice([0.6, 1.0]) for skill in rng.sample(others, 3)})
        years, progression, achievement = rng.uniform(min_years, min_years + 5), rng.choice([0.5, 1.0]), rng.uniform(0.3, 0.8)
        listed = list(depth)
        title = rng.choice([role for role in info["roles"] if role != offer["title"]])
    else:
        cv_domain = rng.choice([name for name in DOMAINS if name != domain])
        chosen = rng.sample(list(DOMAINS[cv_domain]["skills"]), 5)
        depth = {skill: rng.choice([0.6, 1.0]) for skill in chosen}
        years, progression, achievement = rng.uniform(1.0, 10.0), rng.choice([0.0, 0.5, 1.0]), rng.uniform(0.1, 0.9)
        listed = list(chosen)
        title = rng.choice(DOMAINS[cv_domain]["roles"])

    facts = Facts(
        archetype=archetype,
        depth_by_skill=depth,
        years=round(years, 2),
        progression=progression,
        achievement=achievement,
        must_have_met=all(depth.get(item, 0.0) > 0 for item in must),
        years_met=years >= min_years,
    )
    cv = _render_json(candidate_id, offer, facts, cv_domain, title, listed, use_alias, language, rng)
    template = rng.choice(template_ids)
    return {"candidate_id": candidate_id, "facts": facts, "cv_json": cv, "cv_text": render_text(cv, template, rng), "template_id": f"t{template}", "language": language}


def _render_json(candidate_id, offer, facts, cv_domain, title, listed, use_alias, language, rng) -> dict[str, Any]:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    end_year = 2026
    months_total = max(4, int(round(facts.years * 12)))
    number_jobs = 1 if months_total < 24 else rng.randint(2, 3)
    cuts = sorted(rng.sample(range(3, months_total - 2), number_jobs - 1)) if number_jobs > 1 else []
    spans = [b - a for a, b in zip([0, *cuts], [*cuts, months_total])]
    roles_by_time: list[str] = []
    levels = ["Junior", "", "Senior"]
    for index in range(number_jobs):
        if facts.progression >= 1.0:
            level = levels[2 - (number_jobs - 1 - index)]
        elif facts.progression >= 0.5 and index == number_jobs - 1:
            level = "Confirmed" if language == "en" else "Confirmé"
        else:
            level = ""
        roles_by_time.append(f"{level} {title}".strip())

    skills = list(facts.depth_by_skill.items())
    rng.shuffle(skills)
    assigned: list[list[str]] = [[] for _ in range(number_jobs)]
    for skill, depth in skills:
        if depth <= 0.35:
            continue
        slot = rng.randrange(number_jobs)
        wording = _skill_wording(rng, skill, cv_domain, use_alias)
        assigned[slot].append(_mission(rng, wording, depth >= 1.0, cv_domain, language))
    for slot in assigned:
        slot.append(rng.choice(FILLER))
        rng.shuffle(slot)

    style = rng.randrange(4)
    cursor_year, cursor_month = end_year, 9
    experiences = []
    for index in reversed(range(number_jobs)):
        end_text = "présent" if index == number_jobs - 1 and language == "fr" else ("present" if index == number_jobs - 1 else _format_month(cursor_year, cursor_month, style))
        absolute = cursor_year * 12 + (cursor_month - 1) - spans[index]
        start_year, start_month = absolute // 12, absolute % 12 + 1
        experiences.append({
            "poste": roles_by_time[index],
            "entreprise": _company(rng),
            "date_debut": _format_month(start_year, start_month, style),
            "date_fin": end_text,
            "missions": assigned[index],
        })
        cursor_year, cursor_month = start_year, start_month

    degree, _ = rng.choice(DEGREES)
    return {
        "identite": {"nom": last, "prenom": first, "email": f"{first.lower()}.{candidate_id.lower()}@example.org", "telephone": f"06{rng.randint(10_000_000, 99_999_999)}"},
        "titre": roles_by_time[-1],
        "resume_professionnel": (
            f"{title} avec environ {max(1, round(facts.years))} ans d'expérience." if language == "fr" else f"{title} with about {max(1, round(facts.years))} years of experience."
        ),
        "competences_techniques": listed,
        "competences_transversales": rng.sample(SOFT, 3),
        "langues": rng.sample(["French", "English", "Arabic", "Spanish"], 2),
        "experiences_professionnelles": experiences,
        "formations": [{"diplome": degree, "etablissement": rng.choice(SCHOOLS), "annee": str(rng.randint(2000, 2023))}],
        "certifications": [],
        "projets": [],
    }


def render_text(cv: dict[str, Any], template: int, rng: random.Random) -> str:
    """Eight layouts: four for training, four unseen, so evaluation is not template-matched."""
    identity = cv["identite"]
    labels = {
        "skills": ["Compétences", "COMPÉTENCES TECHNIQUES", "Outils et savoir-faire", "Skills", "Technical skills", "Stack", "Expertise", "Compétences clés"][template],
        "exp": ["Expérience", "PARCOURS PROFESSIONNEL", "Expériences", "Experience", "Work history", "Career", "Employment", "Parcours"][template],
        "edu": ["Formation", "DIPLÔMES", "Études", "Education", "Academic background", "Degrees", "Studies", "Cursus"][template],
        "soft": ["Qualités", "SAVOIR-ÊTRE", "Atouts", "Soft skills", "Strengths", "Personal skills", "Attributes", "Aptitudes"][template],
        "lang": ["Langues", "LANGUES", "Langues parlées", "Languages", "Spoken languages", "Languages", "Language skills", "Idiomas / langues"][template],
    }
    bullet = ["- ", "• ", "* ", "– ", "> ", "· ", "o ", "+ "][template]
    name = f"{identity['prenom']} {identity['nom']}"
    head = [name, cv["titre"], f"{identity['email']} | {identity['telephone']}", cv["resume_professionnel"]]
    exp_lines = [labels["exp"]]
    for item in cv["experiences_professionnelles"]:
        if template % 2 == 0:
            exp_lines.append(f"{item['poste']} - {item['entreprise']} ({item['date_debut']} - {item['date_fin']})")
        else:
            exp_lines.append(f"{item['date_debut']} - {item['date_fin']} | {item['entreprise']} | {item['poste']}")
        exp_lines.extend(f"{bullet}{mission}" for mission in item["missions"])
    skills_section = [labels["skills"], ", ".join(cv["competences_techniques"])] if cv["competences_techniques"] else []
    soft_section = [labels["soft"], ", ".join(cv["competences_transversales"])]
    lang_section = [labels["lang"], ", ".join(cv["langues"])]
    edu = cv["formations"][0]
    edu_section = [labels["edu"], f"{edu['diplome']}, {edu['etablissement']}, {edu['annee']}"]
    orderings = [
        (skills_section, exp_lines, edu_section, soft_section, lang_section),
        (exp_lines, skills_section, edu_section, lang_section, soft_section),
        (exp_lines, edu_section, skills_section, soft_section, lang_section),
        (skills_section, edu_section, exp_lines, lang_section, soft_section),
    ]
    sections = orderings[template % 4]
    return "\n".join(head + [line for section in sections for line in ("", *section)]).strip()


def make_mission(mission_id: str, domain: str, n_candidates: int, seed: int, template_ids: tuple[int, ...]) -> dict[str, Any]:
    rng = random.Random(seed)
    offer = make_offer(f"offer-{mission_id}", domain, rng)
    names = list(ARCHETYPES)
    weights = list(ARCHETYPES.values())
    candidates = []
    for index in range(n_candidates):
        archetype = rng.choices(names, weights)[0]
        record = make_candidate(f"{mission_id}-c{index:03d}", offer, archetype, rng, template_ids)
        facts: Facts = record["facts"]
        label_rng = random.Random(f"{seed}:{index}:labels")
        relevance_by_truth = {}
        ratings = {}
        for truth, truth_weights in TRUTH_MODELS.items():
            value = utility(facts, offer, truth_weights)
            first = rating(value + label_rng.gauss(0, ANNOTATOR_NOISE))
            second = rating(value + label_rng.gauss(0, ANNOTATOR_NOISE))
            relevance_by_truth[truth] = (first + second) / 2
            ratings[truth] = (first, second)
        truth_phi = facts.must_have_met and facts.years_met
        phi_first = int(truth_phi) if label_rng.random() > 0.03 else int(not truth_phi)
        phi_second = int(truth_phi) if label_rng.random() > 0.03 else int(not truth_phi)
        candidates.append(
            {
                "candidate_id": record["candidate_id"],
                "template_id": record["template_id"],
                "language": record["language"],
                "archetype": archetype,
                "cv_text": record["cv_text"],
                "cv_gold": record["cv_json"],
                "skills_gold": record["cv_json"]["competences_techniques"],
                "phi_gt": int(truth_phi),
                "phi_ratings": [phi_first, phi_second],
                "relevance": relevance_by_truth["balanced"],
                "relevance_by_truth": relevance_by_truth,
                "ratings_by_truth": ratings,
                "score_gt": relevance_by_truth["balanced"] / 4,
                "facts": {
                    "depth_by_skill": facts.depth_by_skill,
                    "years": facts.years,
                    "progression": facts.progression,
                    "achievement": facts.achievement,
                },
            }
        )
    return {"mission_id": mission_id, "domain": domain, "held_out_domain": domain in HELD_OUT_DOMAINS, "offer": offer, "candidates": candidates}


def gold_rerank_output(candidate: dict[str, Any], offer: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Target rerank answer for fine-tuning, computed from facts, quoting the CV exactly."""
    facts = candidate["facts"]
    depth = facts["depth_by_skill"]
    cv = candidate["cv_gold"]
    must = offer["must_have"]
    nice = offer["nice_to_have"]
    tech = sum(depth.get(item, 0.0) for item in must) / max(1, len(must)) * 0.8 + 0.2 * sum(1 for item in nice if depth.get(item, 0.0) > 0) / max(1, len(nice))
    experience = min(1.0, facts["years"] / (offer["min_years"] + 4)) * (0.5 + 0.5 * facts["achievement"])
    missions = []
    for exp_index, item in enumerate(cv["experiences_professionnelles"]):
        for mission_index, mission in enumerate(item["missions"]):
            missions.append((exp_index, mission_index, mission))
    strong = [entry for entry in missions if any(char.isdigit() for char in entry[2])]
    weak = [entry for entry in missions if entry not in strong]
    rng.shuffle(strong)
    rng.shuffle(weak)

    def evidence(entries: list, section: str, claim: str) -> list[dict[str, str]]:
        rows = []
        for exp_index, mission_index, mission in entries:
            quote = mission[:200]
            rows.append({"claim": claim, "json_path": f"experiences_professionnelles[{exp_index}].missions[{mission_index}]", "verbatim": quote, "section": section})
        return rows

    tech_entries = (strong or weak)[:2]
    exp_entries = (strong or weak)[:2]
    trajectory_entries = weak[:1] or strong[:1]
    sections = [
        {"section": "tech", "score": round(tech, 2), "reasoning": "Required skills compared with delivered work." if strong else "Skills are listed without delivered work.", "evidence": evidence(tech_entries, "tech", "Skill use described in this mission")},
        {"section": "experience", "score": round(experience, 2), "reasoning": "Duration and measurable outcomes.", "evidence": evidence(exp_entries, "experience", "Relevant experience and outcome")},
        {"section": "trajectory", "score": round(facts["progression"], 2), "reasoning": "Evolution of role level over time.", "evidence": evidence(trajectory_entries, "trajectory", "Role content over time")},
        {"section": "transversal", "score": 0.5, "reasoning": "Limited direct evidence.", "evidence": evidence(trajectory_entries, "transversal", "Team or coordination work")},
    ]
    return {"sections": sections, "to_clarify": []}

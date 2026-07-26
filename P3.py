# ============================================================
# PROJECT 3: AI Recommendation Logic — DecodeLabs 2026
# Tech Stack Recommender: The Digital Matchmaker
# Pipeline: User Skills → TF-IDF → Cosine Similarity → Top-N
# ============================================================

import math
from collections import Counter


# ============================================================
# THE DATASET: Job Roles as "Items" (raw_skills equivalent)
# Each role has a tag list — the shared vocabulary space.
# Item features and user features MUST use the same vocabulary.
# ============================================================

JOB_ROLES = [
    {
        "title": "Data Scientist",
        "tags": ["python", "machine learning", "sql", "data analysis",
                 "statistics", "tensorflow", "numpy", "pandas", "visualization"]
    },
    {
        "title": "Backend Developer",
        "tags": ["python", "java", "sql", "apis", "django",
                 "rest", "databases", "docker", "git"]
    },
    {
        "title": "DevOps Engineer",
        "tags": ["aws", "docker", "kubernetes", "ci/cd", "linux",
                 "automation", "git", "cloud", "shell scripting"]
    },
    {
        "title": "Frontend Developer",
        "tags": ["javascript", "html", "css", "react", "ui/ux",
                 "typescript", "git", "figma", "web design"]
    },
    {
        "title": "ML Engineer",
        "tags": ["python", "machine learning", "tensorflow", "deep learning",
                 "data pipelines", "docker", "cloud", "apis", "numpy"]
    },
    {
        "title": "Cloud Architect",
        "tags": ["aws", "cloud", "kubernetes", "networking", "security",
                 "automation", "terraform", "ci/cd", "linux"]
    },
    {
        "title": "Data Engineer",
        "tags": ["python", "sql", "data pipelines", "spark", "aws",
                 "kafka", "databases", "cloud", "etl"]
    },
    {
        "title": "Cybersecurity Analyst",
        "tags": ["networking", "linux", "security", "ethical hacking",
                 "python", "firewalls", "cryptography", "shell scripting", "siem"]
    },
    {
        "title": "Full Stack Developer",
        "tags": ["python", "javascript", "react", "sql", "apis",
                 "docker", "git", "html", "css"]
    },
    {
        "title": "AI Research Engineer",
        "tags": ["python", "deep learning", "machine learning", "tensorflow",
                 "mathematics", "numpy", "statistics", "research", "data analysis"]
    },
    {
        "title": "Mobile App Developer",
        "tags": ["java", "kotlin", "swift", "react", "ui/ux",
                 "apis", "git", "databases", "figma"]
    },
    {
        "title": "Systems Administrator",
        "tags": ["linux", "networking", "shell scripting", "automation",
                 "security", "databases", "cloud", "docker", "monitoring"]
    },
]


# ============================================================
# STEP 1 — VECTOR MAPPING: Build the Shared Vocabulary Space
# "Machines understand numbers, not words." — P3 Slide
# All items and user profile map to the SAME vocabulary.
# ============================================================

def build_vocabulary(job_roles):
    """
    Extract every unique tag across all job roles.
    This forms our shared mathematical space.
    Vocabulary consistency is critical — mismatches cause similarity math to fail.
    """
    vocab = set()
    for role in job_roles:
        for tag in role["tags"]:
            vocab.add(tag.lower())
    return sorted(list(vocab))  # Sorted for consistent indexing


def tags_to_binary_vector(tags, vocabulary):
    """
    Binary vector: 1 if tag present, 0 if absent.
    [1, 0, 1] — as shown in the Vector Mapping slide.
    """
    tag_set = set(t.lower() for t in tags)
    return [1 if word in tag_set else 0 for word in vocabulary]


# ============================================================
# TF-IDF WEIGHTING: Upgrade from Binary to Weighted Vectors
# "Unique and descriptive tags exert greater impact." — P3 Slide
# TF: How often term appears in THIS item.
# IDF: Penalizes terms common across ALL items (log dampening).
# ============================================================

def compute_tf(tags):
    """
    TF = Count of term t in document / Total terms in document.
    """
    count = Counter(t.lower() for t in tags)
    total = len(tags)
    return {term: freq / total for term, freq in count.items()}


def compute_idf(job_roles, vocabulary):
    """
    IDF = log(Total Documents / Documents containing term t)
    Logarithm applies the dampening effect shown in the slide.
    """
    total_docs = len(job_roles)
    idf = {}
    for term in vocabulary:
        docs_with_term = sum(
            1 for role in job_roles
            if term in [t.lower() for t in role["tags"]]
        )
        # +1 smoothing prevents division by zero for unseen terms
        idf[term] = math.log(total_docs / (docs_with_term + 1)) + 1
    return idf


def compute_tfidf_vector(tags, vocabulary, idf):
    """
    TF-IDF vector = TF(term) × IDF(term) for each term in vocabulary.
    Generic terms get low weight. Specific terms get high weight.
    """
    tf = compute_tf(tags)
    vector = []
    for term in vocabulary:
        tf_val = tf.get(term, 0.0)
        idf_val = idf.get(term, 1.0)
        vector.append(tf_val * idf_val)
    return vector


# ============================================================
# COSINE SIMILARITY: The Industry Standard (P3 Slide)
# cos(θ) = A·B / (||A|| × ||B||)
# Score 1 = Perfectly aligned | Score 0 = No overlap
# Magnitude-invariant — focuses purely on ORIENTATION.
# Why not Euclidean? Sensitive to magnitude, fails at scale.
# ============================================================

def cosine_similarity(vec_a, vec_b):
    """
    Dot product of A and B divided by product of their magnitudes.
    Returns a score between 0 (no match) and 1 (perfect match).
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    magnitude_a = math.sqrt(sum(a ** 2 for a in vec_a))
    magnitude_b = math.sqrt(sum(b ** 2 for b in vec_b))

    # Cold Start guard: zero vector → zero magnitude → undefined similarity
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# ============================================================
# COLD START HANDLER: The Achilles Heel (P3 Slide)
# User Cold Start = vector of zeros → similarity always 0.
# Solution: Onboarding Survey forces the ingestion step.
# Also provides Trending Fallback when profile is empty.
# ============================================================

TRENDING_FALLBACK = [
    "Data Scientist",
    "Full Stack Developer",
    "DevOps Engineer"
]

def handle_cold_start():
    """
    Onboarding Survey Strategy: Ask user to select initial topics.
    This bootstraps a baseline vector, bypassing the zero-vector problem.
    """
    print("\n  [COLD START DETECTED] No skills entered.")
    print("  Activating Onboarding Survey to bootstrap your profile...\n")

    survey_options = [
        "python", "web design", "cloud", "data analysis",
        "machine learning", "networking", "mobile apps", "automation"
    ]

    print("  Select your areas of interest (enter numbers, e.g. 1 3 5):")
    for i, option in enumerate(survey_options, 1):
        print(f"    {i}. {option.title()}")

    choices = input("\n  Your choices: ").strip().split()
    selected = []
    for c in choices:
        if c.isdigit() and 1 <= int(c) <= len(survey_options):
            selected.append(survey_options[int(c) - 1])

    if not selected:
        print("\n  No selection made. Showing Trending Fallback recommendations.")
        print("  [TRENDING FALLBACK] Most popular roles right now:")
        for i, role in enumerate(TRENDING_FALLBACK, 1):
            print(f"    {i}. {role}")
        return None

    return selected


# ============================================================
# THE 4-STEP RANKING PIPELINE (P3 Slide)
# Step 1: Ingestion  → Capture user state (min 3 inputs)
# Step 2: Scoring    → Cosine similarity per item
# Step 3: Sorting    → Descending order by score
# Step 4: Filtering  → Truncate to Top-N (prevent choice overload)
# ============================================================

def step1_ingest_user_profile():
    """
    STEP 1 — INGESTION: Capture the user state.
    Minimum 3 skills required for sufficient data density.
    """
    print("=" * 60)
    print("  STEP 1 — INGESTION: USER PROFILE CAPTURE")
    print("=" * 60)
    print("  Enter at least 3 skills/interests (comma-separated).")
    print("  Examples: python, machine learning, sql, aws, docker\n")

    raw = input("  Your skills: ").strip()
    skills = [s.strip().lower() for s in raw.split(",") if s.strip()]

    # Cold Start check
    if len(skills) < 3:
        bootstrapped = handle_cold_start()
        if bootstrapped is None:
            return None
        skills = bootstrapped

    print(f"\n  Profile ingested: {skills}")
    return skills


def step2_score(user_skills, job_roles, vocabulary, idf):
    """
    STEP 2 — SCORING: Calculate cosine similarity for every item.
    User profile vector vs. each job role's TF-IDF vector.
    """
    user_vector = compute_tfidf_vector(user_skills, vocabulary, idf)

    scored = []
    for role in job_roles:
        role_vector = compute_tfidf_vector(role["tags"], vocabulary, idf)
        score = cosine_similarity(user_vector, role_vector)
        scored.append({
            "title": role["title"],
            "tags": role["tags"],
            "score": score
        })
    return scored


def step3_sort(scored_roles):
    """
    STEP 3 — SORTING: Descending order by cosine similarity score.
    Most relevant items pushed to the top.
    """
    return sorted(scored_roles, key=lambda x: x["score"], reverse=True)


def step4_filter(sorted_roles, top_n=3):
    """
    STEP 4 — FILTERING: Truncate to Top-N to prevent choice overload.
    "The final step cuts off the list at a designated point." — P3 Slide
    """
    return sorted_roles[:top_n]


# ============================================================
# OUTPUT: Display Ranked Recommendations
# Show role, match %, and matching tags for transparency.
# ============================================================

def display_recommendations(top_roles, user_skills):
    """
    Render the Top-N list with scores and matched skill tags.
    Transparency = traceability (the White Box principle from P1).
    """
    print()
    print("=" * 60)
    print("  OUTPUT: YOUR TOP CAREER RECOMMENDATIONS")
    print("  (Ranked by Cosine Similarity — Angular Alignment)")
    print("=" * 60)

    user_skill_set = set(user_skills)

    for rank, role in enumerate(top_roles, 1):
        score_pct = role["score"] * 100
        matched = [tag for tag in role["tags"] if tag in user_skill_set]
        unmatched = [tag for tag in role["tags"] if tag not in user_skill_set]

        print(f"\n  #{rank}  {role['title']}")
        print(f"       Match Score : {score_pct:.1f}%")
        print(f"       Your Skills : {matched if matched else ['(indirect match via TF-IDF weights)']}")
        print(f"       Skills to Learn: {unmatched[:4]}{'...' if len(unmatched) > 4 else ''}")

    print()
    print("  " + "-" * 56)
    print("  Tip: The more specific your skills, the better the match.")
    print("  TF-IDF rewards specificity and penalizes generic terms.")
    print("=" * 60)


# ============================================================
# FULL SIMILARITY SCORE BREAKDOWN (Transparency Layer)
# Shows all roles and their scores — not just the Top-N.
# ============================================================

def display_full_scores(sorted_roles):
    """
    Full ranking table — all roles with scores for transparency.
    """
    print()
    print("  FULL SCORING TABLE (All Roles):")
    print(f"  {'Rank':>5} | {'Job Role':<28} | {'Cosine Score':>12} | {'Match %':>8}")
    print("  " + "-" * 60)
    for i, role in enumerate(sorted_roles, 1):
        bar = "█" * int(role["score"] * 20)
        print(f"  {i:>5} | {role['title']:<28} | {role['score']:>12.4f} | {role['score']*100:>7.1f}% {bar}")
    print()


# ============================================================
# MAIN ENGINE — IPO Framework
# Input (User State) → Process (Similarity Logic) → Output (Top-N)
# ============================================================

def main():
    print()
    print("=" * 60)
    print("  DECODELABS — PROJECT 3: AI RECOMMENDATION LOGIC")
    print("  The Digital Matchmaker: Tech Stack Recommender")
    print("  Content-Based Filtering | TF-IDF | Cosine Similarity")
    print("=" * 60)

    # --- Build Shared Vocabulary Space ---
    vocabulary = build_vocabulary(JOB_ROLES)
    idf = compute_idf(JOB_ROLES, vocabulary)

    print(f"\n  Vocabulary Space Built: {len(vocabulary)} unique skill dimensions")
    print(f"  Item Catalog Loaded  : {len(JOB_ROLES)} job roles\n")

    run_again = True
    while run_again:

        # STEP 1 — INGESTION
        user_skills = step1_ingest_user_profile()
        if user_skills is None:
            break

        # STEP 2 — SCORING
        print("\n  Running similarity engine...")
        scored = step2_score(user_skills, JOB_ROLES, vocabulary, idf)

        # STEP 3 — SORTING
        sorted_roles = step3_sort(scored)

        # STEP 4 — FILTERING (Top-N)
        top_n = 3
        top_roles = step4_filter(sorted_roles, top_n=top_n)

        # OUTPUT
        display_recommendations(top_roles, user_skills)

        # Full score table
        show_all = input("  Show full scoring table for all roles? (y/n): ").strip().lower()
        if show_all == "y":
            display_full_scores(sorted_roles)

        # Run again?
        again = input("  Try different skills? (y/n): ").strip().lower()
        run_again = again == "y"

    print()
    print("=" * 60)
    print("  PROJECT 3 COMPLETE. THE DIGITAL MATCHMAKER IS BUILT.")
    print("  Next: Neural Collaborative Filtering & Deep Learning")
    print("=" * 60)
    print()


if __name__ == "__main__":
    main()
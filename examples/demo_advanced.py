"""Advanced demo: Persistence, drift tracking, domain inference,
cross-domain analysis, and anomaly detection.

Run from the repo root:
    python examples/demo_advanced.py
"""

import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldmodel import WorldModel


def section(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def main():
    print("Loading World Model...\n")
    wm = WorldModel()

    # -- Setup: same domains and concepts as before --
    wm.add_domain("traffic", "road traffic, driving, vehicles, traffic signals, and road safety")
    wm.add_domain("food", "food, cooking, ingredients, recipes, and cuisine")
    wm.add_domain("biology", "biology, living organisms, anatomy, and life sciences")
    wm.add_domain("emotions", "human emotions, feelings, and psychological states")
    wm.add_domain("medicine", "medical science, diseases, and treatments", parent="biology")

    concepts = [
        ("red", "the color red", ["traffic", "food", "biology", "emotions"]),
        ("stop", "cease movement or halt at an intersection", ["traffic"]),
        ("danger", "potential harm or threat to safety", ["traffic", "biology", "emotions"]),
        ("green", "the color green", ["traffic", "food", "biology"]),
        ("go", "begin or continue movement", ["traffic"]),
        ("light", "a traffic signal light", ["traffic"]),
        ("tomato", "a red round fruit used in cooking", ["food", "biology"]),
        ("pepper", "a spicy red vegetable", ["food", "biology"]),
        ("salad", "a dish of mixed raw vegetables", ["food"]),
        ("ketchup", "a red tomato-based condiment", ["food"]),
        ("blood", "red fluid circulating in the body", ["biology", "medicine"]),
        ("heart", "organ that pumps blood through the body", ["biology", "medicine", "emotions"]),
        ("cell", "basic unit of life in organisms", ["biology"]),
        ("anger", "a strong feeling of displeasure or hostility", ["emotions"]),
        ("love", "deep affection and caring", ["emotions"]),
        ("fear", "an unpleasant emotion caused by threat", ["emotions"]),
        ("passion", "intense enthusiasm or desire", ["emotions"]),
    ]

    for name, desc, domains in concepts:
        wm.add_concept(name, desc, domains=domains)

    print(f"  Built world model: {len(wm._domains)} domains, {len(wm._concepts)} concepts")

    # ==========================================================
    # 1. DOMAIN INFERENCE
    # ==========================================================
    section("DOMAIN INFERENCE")
    print("  Auto-detecting which domains activate for different inputs:\n")

    test_phrases = [
        "I saw a red light while driving home",
        "Add some diced tomatoes to the pasta sauce",
        "The patient has elevated heart rate and blood pressure",
        "I feel so angry I could scream",
        "Red peppers are great in a stir fry",
        "My heart is racing with excitement",
    ]

    for phrase in test_phrases:
        activations = wm.infer_domains(phrase, top_k=3)
        top = ", ".join(f"{a.domain}={a.score:.2f}" for a in activations)
        # Truncate long phrases for display
        display = phrase[:50] + "..." if len(phrase) > 50 else phrase
        print(f'  "{display}"')
        print(f"    -> {top}\n")

    # ==========================================================
    # 2. BLENDED QUERY
    # ==========================================================
    section("BLENDED QUERY (multi-domain)")
    print("  Queries that span multiple domains simultaneously:\n")

    blended_phrases = [
        "My heart is racing",      # biology + emotions
        "Red hot and spicy",       # food + emotions
        "Seeing red on the road",  # traffic + emotions
    ]

    for phrase in blended_phrases:
        results = wm.blended_query(phrase, top_k=5)
        print(f'  "{phrase}"')
        for r in results:
            domains = ", ".join(f"{d}:{s:.2f}" for d, s in r.domain_scores.items())
            print(f"    {r.concept_name:<20} blended={r.blended_score:.4f}  ({domains})")
        print()

    # ==========================================================
    # 3. TEMPORAL DRIFT
    # ==========================================================
    section("TEMPORAL DRIFT TRACKING")
    print("  Updating concept 'heart' and tracking how it moves...\n")

    # Before update
    old_sim_bio = wm.compare("heart", "blood", domain="biology")
    old_sim_emo = wm.compare("heart", "love", domain="emotions")
    print(f"  BEFORE update:")
    print(f"    heart <-> blood (biology):   {old_sim_bio:.4f}")
    print(f"    heart <-> love  (emotions):  {old_sim_emo:.4f}")

    # Update the concept -- add emotional weight to its description
    wm.update_concept(
        "heart",
        description="the emotional and physical center of a person, symbolizing both love and life",
    )

    new_sim_bio = wm.compare("heart", "blood", domain="biology")
    new_sim_emo = wm.compare("heart", "love", domain="emotions")
    print(f"\n  AFTER update (description now emphasizes emotion):")
    print(f"    heart <-> blood (biology):   {new_sim_bio:.4f}  (delta={new_sim_bio - old_sim_bio:+.4f})")
    print(f"    heart <-> love  (emotions):  {new_sim_emo:.4f}  (delta={new_sim_emo - old_sim_emo:+.4f})")

    # Show drift report
    reports = wm.drift_report("heart")
    if reports:
        r = reports[0]
        print(f"\n  Drift report for 'heart':")
        print(f"    Total drift:    {r.total_drift:.4f}")
        print(f"    Biggest shift:  {r.biggest_shift_magnitude:.4f} (domain={r.biggest_shift_domain})")
        print(f"    Stability:      {wm.concept_stability('heart'):.4f}")

    # ==========================================================
    # 4. CROSS-DOMAIN SIMILARITY
    # ==========================================================
    section("CROSS-DOMAIN STRUCTURAL SIMILARITY")
    print("  How similarly do domains organize their shared concepts?\n")

    domain_pairs = [
        ("traffic", "food"),
        ("traffic", "emotions"),
        ("biology", "emotions"),
        ("biology", "food"),
        ("food", "emotions"),
    ]

    for da, db in domain_pairs:
        sim_map = wm.domain_similarity(da, db)
        shared = ", ".join(sim_map.shared_concepts[:5])
        more = f" +{len(sim_map.shared_concepts)-5} more" if len(sim_map.shared_concepts) > 5 else ""
        print(f"  {da} <-> {db}:")
        print(f"    Structural correlation: {sim_map.structural_correlation:.4f}")
        print(f"    Shared concepts: {shared}{more}")
        print()

    # ==========================================================
    # 5. ANALOGIES
    # ==========================================================
    section("CROSS-DOMAIN ANALOGIES")
    print("  Finding structural analogies between biology and emotions:\n")

    analogies = wm.find_analogies("biology", "emotions", top_k=5)
    for a in analogies:
        print(f"  {a.concept_a1} is to {a.concept_a2} in [{a.domain_a}]")
        print(f"    as {a.concept_b1} is to {a.concept_b2} in [{a.domain_b}]")
        print(f"    (structural similarity: {a.structural_similarity:.4f})")
        print()

    # ==========================================================
    # 6. PERSISTENCE
    # ==========================================================
    section("PERSISTENCE (save/load)")

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "my_world_model")
        wm.save(save_path)
        print(f"  Saved to: {save_path}")
        print(f"  Files: {os.listdir(save_path)}")

        # Load it back
        wm2 = WorldModel.load(save_path)
        print(f"  Loaded: {len(wm2._domains)} domains, {len(wm2._concepts)} concepts")

        # Verify it works
        results = wm2.query("red", domain="traffic", top_k=3)
        print(f"\n  Verification -- 'red' in traffic (loaded model):")
        for r in results:
            print(f"    {r.concept.name:<20} score={r.score:.4f}")

        # Compare similarity to original
        orig_sim = wm.compare("red", "stop", domain="traffic")
        loaded_sim = wm2.compare("red", "stop", domain="traffic")
        print(f"\n  red<->stop similarity: original={orig_sim:.4f}, loaded={loaded_sim:.4f}")

    print(f"\n{'-' * 60}")
    print("  Done.")


if __name__ == "__main__":
    main()

"""Demo: How the same concept shifts meaning across domains.

Run from the repo root:
    python examples/demo.py
"""

import sys
import os

# Allow running from repo root without pip install
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldmodel import WorldModel


def print_results(label: str, results):
    print(f"\n{'-' * 60}")
    print(f"  {label}")
    print(f"{'-' * 60}")
    for i, r in enumerate(results, 1):
        domain_tag = f" [{r.domain}]" if r.domain else ""
        print(f"  {i}. {r.concept.name:<20} score={r.score:.4f}{domain_tag}")


def main():
    print("Loading World Model (downloading embedding model on first run)...\n")
    wm = WorldModel()

    # ── Define domains ─────────────────────────────────────────
    print("Creating domains...")
    wm.add_domain("traffic", "road traffic, driving, vehicles, traffic signals, and road safety")
    wm.add_domain("food", "food, cooking, ingredients, recipes, and cuisine")
    wm.add_domain("biology", "biology, living organisms, anatomy, and life sciences")
    wm.add_domain("emotions", "human emotions, feelings, and psychological states")

    # Nested domain example
    wm.add_domain("medicine", "medical science, diseases, and treatments", parent="biology")

    # ── Add concepts ───────────────────────────────────────────
    print("Adding concepts...")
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

    # ── Query "red" across different domains ───────────────────
    print_results(
        '"red" in TRAFFIC context',
        wm.query("red", domain="traffic", top_k=5),
    )

    print_results(
        '"red" in FOOD context',
        wm.query("red", domain="food", top_k=5),
    )

    print_results(
        '"red" in BIOLOGY context',
        wm.query("red", domain="biology", top_k=5),
    )

    print_results(
        '"red" in EMOTIONS context',
        wm.query("red", domain="emotions", top_k=5),
    )

    print_results(
        '"red" GLOBALLY (no domain scope)',
        wm.query("red", top_k=8),
    )

    # ── Compare: same pair, different contexts ─────────────────
    print(f"\n{'=' * 60}")
    print("  CONTEXT-DEPENDENT SIMILARITY")
    print(f"{'=' * 60}")

    pairs = [
        ("red", "stop"),
        ("red", "tomato"),
        ("red", "blood"),
        ("red", "anger"),
        ("heart", "love"),
    ]
    domains_to_check = ["traffic", "food", "biology", "emotions"]

    for a, b in pairs:
        print(f"\n  {a} <-> {b}:")
        # Global similarity
        global_sim = wm.compare(a, b)
        print(f"    {'global':<12} = {global_sim:.4f}")

        # Per-domain (only if both concepts are in that domain)
        ca = wm.get_concept(a)
        cb = wm.get_concept(b)
        for d in domains_to_check:
            if d in ca.domain_names and d in cb.domain_names:
                sim = wm.compare(a, b, domain=d)
                print(f"    {d:<12} = {sim:.4f}")

    # ── Scoped view (zoom) ─────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  SCOPED VIEW: Zooming into 'biology'")
    print(f"{'=' * 60}")

    bio_view = wm.zoom("biology")
    print_results(
        'Query "vital organ" through biology scope',
        bio_view.query("vital organ", top_k=5),
    )

    # ── Auto-integration ───────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  AUTO-INTEGRATION: Adding 'ambulance' without specifying domains")
    print(f"{'=' * 60}")

    ambulance = wm.integrate(
        "ambulance",
        "an emergency vehicle used to transport injured people to hospital",
        similarity_threshold=0.25,
    )
    print(f"  Auto-assigned domains: {ambulance.domain_names}")

    # ── Hierarchical zoom ──────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  HIERARCHICAL ZOOM: biology > medicine")
    print(f"{'=' * 60}")

    med_view = wm.zoom("medicine")
    print_results(
        'Query "red fluid" through medicine scope',
        med_view.query("red fluid", top_k=3),
    )

    print(f"\n{'-' * 60}")
    print("  Done.")


if __name__ == "__main__":
    main()

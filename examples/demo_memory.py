"""Demo: Contextual AI Memory Layer

Simulates an AI assistant that remembers across sessions with
context-dependent recall.  The same query returns different memories
depending on the current conversational context.

Run from the repo root:
    python examples/demo_memory.py
"""

import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldmodel.memory_engine import MemoryEngine


def section(title: str):
    print(f"\n{'=' * 64}")
    print(f"  {title}")
    print(f"{'=' * 64}")


def show_recall(results, indent=4):
    pad = " " * indent
    if not results:
        print(f"{pad}(no memories recalled)")
        return
    for r in results:
        print(f"{pad}[{r.relevance:.2f}] {r.memory.content}")
        print(f"{pad}       domain={r.active_domain}  strength={r.memory.strength:.2f}  accessed={r.memory.access_count}x")


def main():
    print("Initializing Contextual Memory Engine...\n")
    engine = MemoryEngine()

    # ==========================================================
    # Setup: Define the domains an AI assistant would care about
    # ==========================================================
    section("SETUP: Defining life domains")

    domains = [
        ("work", "professional work, career, projects, colleagues, meetings, deadlines"),
        ("personal", "personal life, family, friends, relationships, hobbies"),
        ("health", "health, fitness, exercise, medical, nutrition, wellness"),
        ("finance", "money, budgets, investments, savings, expenses, financial planning"),
        ("learning", "education, skills, courses, books, personal development"),
    ]

    for name, desc in domains:
        engine.define_domain(name, desc)
        print(f"  + {name}: {desc[:50]}...")

    # ==========================================================
    # Session 1: User tells the assistant about their life
    # ==========================================================
    section("SESSION 1: Getting to know the user")
    print("  (User shares information across different life areas)\n")

    session1_inputs = [
        "I'm a software engineer at TechCorp working on the payments team",
        "My manager Sarah is great but she expects weekly status reports",
        "I'm training for a half marathon in October",
        "I've been doing interval training three times a week",
        "My wife Emma and I are planning a trip to Japan next spring",
        "We're trying to save $5000 for the Japan trip by March",
        "I'm taking an online course on machine learning",
        "John on my team is the backend expert I pair program with",
        "Emma's birthday is coming up, she loves photography",
        "I need to refinance our mortgage, rates are dropping",
    ]

    for text in session1_inputs:
        mem = engine.ingest(text, source="conversation_session_1")
        domains_str = ", ".join(mem.domains) if mem.domains else "none"
        print(f"  Ingested: \"{text[:55]}...\"")
        print(f"            -> domains: [{domains_str}]")

    print(f"\n  Total memories: {len(engine._memories)}")

    # ==========================================================
    # Session 2: Context-dependent recall
    # ==========================================================
    section("SESSION 2: Context-dependent recall")
    print("  Same query, different conversational contexts:\n")

    print("  --- Query: \"Tell me about my plans\" ---\n")

    print("  Context: 'work standup meeting'")
    results = engine.recall("Tell me about my plans", context="work standup meeting")
    show_recall(results)

    print("\n  Context: 'personal weekend chat'")
    results = engine.recall("Tell me about my plans", context="personal weekend chat")
    show_recall(results)

    print("\n  Context: 'financial planning session'")
    results = engine.recall("Tell me about my plans", context="financial planning session")
    show_recall(results)

    # --

    print(f"\n  --- Query: \"What about John?\" ---\n")

    print("  Context: 'code review at work'")
    results = engine.recall("What about John", context="code review at work")
    show_recall(results)

    print("\n  Context: 'no context (global)'")
    results = engine.recall("What about John")
    show_recall(results)

    # --

    print(f"\n  --- Query: \"training progress\" ---\n")

    print("  Context: 'health and fitness check-in'")
    results = engine.recall("training progress", context="health and fitness check-in")
    show_recall(results)

    print("\n  Context: 'learning new skills'")
    results = engine.recall("training progress", context="learning new skills")
    show_recall(results)

    # ==========================================================
    # Session 3: Memory evolution (updating existing knowledge)
    # ==========================================================
    section("SESSION 3: Memory evolution")
    print("  User provides updates -- watch the memory drift:\n")

    updates = [
        "Sarah told me I'm being considered for a promotion to senior engineer",
        "Hit a new personal record in my 10K training run today",
        "Emma and I decided to extend the Japan trip to three weeks",
        "The machine learning course is harder than expected, switching to a beginner one",
    ]

    for text in updates:
        mem = engine.ingest(text, source="conversation_session_3")
        print(f"  Updated: \"{text[:60]}...\"")
        print(f"           -> domains: [{', '.join(mem.domains)}]")

    # Show how recall has evolved
    print(f"\n  --- Recall after updates ---\n")
    print("  Context: 'career development'")
    results = engine.recall("promotion and career growth", context="career development")
    show_recall(results)

    # ==========================================================
    # Reflection: AI-generated insights
    # ==========================================================
    section("REFLECTION: Analyzing memory structure")

    insights = engine.reflect()
    if insights:
        for insight in insights[:8]:
            print(f"  [{insight.type.upper()}] {insight.description[:90]}")
            print(f"           confidence={insight.confidence:.2f}  domains={insight.domains}")
            print()
    else:
        print("  No insights generated yet (need more data).")

    # ==========================================================
    # Stats
    # ==========================================================
    section("MEMORY STATISTICS")
    stats = engine.stats()
    print(f"  Total memories:    {stats['total_memories']}")
    print(f"  Avg strength:      {stats['avg_strength']}")
    print(f"  Strongest memory:  {stats['strongest']}")
    print(f"  Memories by domain:")
    for d, count in stats["domains"].items():
        print(f"    {d:<15} {count} memories")

    # ==========================================================
    # Persistence: Save and reload
    # ==========================================================
    section("PERSISTENCE: Save, reload, and verify")

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "ai_memory")
        engine.save(save_path)
        print(f"  Saved to disk: {os.listdir(save_path)}")

        # Reload
        engine2 = MemoryEngine.load(save_path)
        print(f"  Loaded: {len(engine2._memories)} memories")

        # Verify context-dependent recall works after reload
        print("\n  Verification -- recall after reload:")
        print("  Context: 'weekend plans with family'")
        results = engine2.recall(
            "What are our upcoming plans",
            context="weekend plans with family",
        )
        show_recall(results)

    print(f"\n{'-' * 64}")
    print("  Done.")


if __name__ == "__main__":
    main()

"""Software Engineering Domain Package for Engram.

Provides a rich, pre-configured domain hierarchy and seed concepts
that give an AI agent deep contextual understanding of software
engineering.  The same term means different things in different
sub-domains:

- "branch" in version_control -> git branch, merge, rebase
- "branch" in architecture -> conditional logic, decision path
- "pipeline" in devops -> CI/CD pipeline, deployment stages
- "pipeline" in architecture -> data pipeline, processing chain
- "test" in testing -> unit test, integration test, assertions
- "test" in devops -> staging environment, smoke test
- "container" in devops -> Docker, Kubernetes, runtime isolation
- "container" in architecture -> dependency injection container

Usage:
    from worldmodel.memory_engine import MemoryEngine
    from engram.domains.software_engineering import apply_swe_domains

    engine = MemoryEngine()
    apply_swe_domains(engine)

    # Now the engine understands SWE context:
    engine.ingest("The CI pipeline is failing on the auth service")
    engine.recall("What's broken?", context="deployment standup")
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from worldmodel.memory_engine import MemoryEngine


# ── Domain definitions ───────────────────────────────────────────

DOMAINS: list[tuple[str, str, str | None]] = [
    # (name, description, parent)

    # Top-level SWE domains
    (
        "codebase",
        "source code, files, modules, packages, imports, code structure and organization",
        None,
    ),
    (
        "architecture",
        "software architecture, system design, design patterns, abstractions, "
        "components, services, APIs, data models, and technical decisions",
        None,
    ),
    (
        "debugging",
        "bugs, errors, exceptions, stack traces, debugging, troubleshooting, "
        "root cause analysis, and issue investigation",
        None,
    ),
    (
        "testing",
        "software testing, unit tests, integration tests, end-to-end tests, "
        "test coverage, assertions, mocking, and test frameworks",
        None,
    ),
    (
        "devops",
        "deployment, CI/CD, infrastructure, containers, orchestration, "
        "monitoring, logging, cloud services, and production operations",
        None,
    ),
    (
        "version_control",
        "git, version control, branches, commits, pull requests, code review, "
        "merge conflicts, and collaboration workflows",
        None,
    ),
    (
        "performance",
        "performance optimization, profiling, benchmarks, latency, throughput, "
        "memory usage, caching, and scalability",
        None,
    ),
    (
        "security",
        "application security, authentication, authorization, encryption, "
        "vulnerabilities, OWASP, secrets management, and access control",
        None,
    ),

    # Sub-domains under architecture
    (
        "frontend",
        "frontend development, UI components, React, CSS, HTML, browser APIs, "
        "state management, and user interface design",
        "architecture",
    ),
    (
        "backend",
        "backend development, server-side logic, APIs, REST, GraphQL, "
        "databases, ORM, middleware, and server frameworks",
        "architecture",
    ),
    (
        "data",
        "data engineering, databases, SQL, NoSQL, data pipelines, ETL, "
        "data models, schemas, migrations, and data storage",
        "architecture",
    ),

    # Sub-domains under devops
    (
        "ci_cd",
        "continuous integration, continuous deployment, build pipelines, "
        "GitHub Actions, automated testing in CI, deployment automation",
        "devops",
    ),
    (
        "infrastructure",
        "cloud infrastructure, AWS, GCP, Azure, Terraform, Kubernetes, "
        "Docker, networking, load balancing, and infrastructure as code",
        "devops",
    ),
    (
        "observability",
        "monitoring, logging, tracing, alerting, metrics, dashboards, "
        "error tracking, APM, and production visibility",
        "devops",
    ),
]


# ── Seed concepts ────────────────────────────────────────────────
# These give the engine an initial understanding of key SWE
# concepts and how they relate across domains.

SEED_CONCEPTS: list[tuple[str, str, list[str]]] = [
    # (name, description, domains)

    # Cross-cutting concepts (appear differently across domains)
    (
        "swe:error",
        "an error, exception, or failure in software execution",
        ["debugging", "testing", "observability"],
    ),
    (
        "swe:dependency",
        "a software dependency, package, library, or module that code relies on",
        ["codebase", "architecture", "devops"],
    ),
    (
        "swe:config",
        "configuration settings, environment variables, feature flags, and runtime parameters",
        ["codebase", "devops", "infrastructure"],
    ),
    (
        "swe:api",
        "an API endpoint, interface contract, request/response protocol",
        ["architecture", "backend", "frontend"],
    ),
    (
        "swe:migration",
        "a migration of data schema, database structure, or system version",
        ["data", "architecture", "devops"],
    ),
    (
        "swe:cache",
        "caching layer for performance, including in-memory, CDN, and database query caches",
        ["performance", "backend", "infrastructure"],
    ),

    # Architecture concepts
    (
        "swe:microservice",
        "a microservice, independent deployable unit with its own data store",
        ["architecture", "backend", "infrastructure"],
    ),
    (
        "swe:design_pattern",
        "a design pattern like singleton, factory, observer, or strategy",
        ["architecture", "codebase"],
    ),
    (
        "swe:tech_debt",
        "technical debt, shortcuts, workarounds, and deferred refactoring",
        ["architecture", "codebase"],
    ),

    # Debugging concepts
    (
        "swe:stack_trace",
        "a stack trace or traceback showing the call chain leading to an error",
        ["debugging", "observability"],
    ),
    (
        "swe:regression",
        "a regression bug where previously working functionality breaks",
        ["debugging", "testing", "version_control"],
    ),

    # Testing concepts
    (
        "swe:coverage",
        "test coverage percentage measuring how much code is exercised by tests",
        ["testing", "ci_cd"],
    ),
    (
        "swe:mock",
        "a mock, stub, or fake object used to isolate units under test",
        ["testing", "architecture"],
    ),

    # DevOps concepts
    (
        "swe:deploy",
        "a deployment, release, or rollout of code to production",
        ["devops", "ci_cd"],
    ),
    (
        "swe:container",
        "a container image (Docker) packaging an application with its runtime",
        ["infrastructure", "devops"],
    ),
    (
        "swe:incident",
        "a production incident, outage, or service degradation",
        ["observability", "debugging", "devops"],
    ),

    # Version control concepts
    (
        "swe:pull_request",
        "a pull request or merge request for code review and integration",
        ["version_control", "ci_cd"],
    ),
    (
        "swe:merge_conflict",
        "a merge conflict when two branches modify the same code",
        ["version_control", "codebase"],
    ),

    # Performance concepts
    (
        "swe:bottleneck",
        "a performance bottleneck, hotspot, or slow path in the system",
        ["performance", "debugging", "architecture"],
    ),
    (
        "swe:latency",
        "response time, latency, or delay in request processing",
        ["performance", "observability", "backend"],
    ),

    # Security concepts
    (
        "swe:vulnerability",
        "a security vulnerability, CVE, or exploitable weakness",
        ["security", "debugging"],
    ),
    (
        "swe:auth",
        "authentication and authorization: login, tokens, sessions, permissions",
        ["security", "backend", "architecture"],
    ),
]


# ── Apply function ───────────────────────────────────────────────

def apply_swe_domains(
    engine: "MemoryEngine",
    include_seeds: bool = True,
) -> dict[str, int]:
    """Configure a MemoryEngine with software engineering domains.

    Sets up the full SWE domain hierarchy and optionally seeds the
    engine with cross-domain concepts that establish how key SWE
    terms relate across different contexts.

    Args:
        engine: The MemoryEngine to configure.
        include_seeds: If True (default), also ingest seed concepts
            that establish cross-domain relationships.

    Returns:
        Summary dict with counts of domains and seeds added.
    """
    # Add domains (order matters -- parents before children)
    for name, description, parent in DOMAINS:
        engine.define_domain(name, description, parent=parent)

    seeds_added = 0
    if include_seeds:
        for name, description, domains in SEED_CONCEPTS:
            engine.ingest(
                content=description,
                source="swe_domain_pack",
                key=name,
                domains=domains,
                tags={"seed": True, "domain_pack": "software_engineering"},
            )
            seeds_added += 1

    return {
        "domains_added": len(DOMAINS),
        "seeds_added": seeds_added,
    }


# ── Convenience: quick-start engine ─────────────────────────────

def create_swe_engine(model_name: str = "all-MiniLM-L6-v2") -> "MemoryEngine":
    """Create a MemoryEngine pre-configured for software engineering.

    One-liner to get a fully set up SWE memory engine:

        from engram.domains.software_engineering import create_swe_engine
        engine = create_swe_engine()
        engine.ingest("The auth service is throwing 401 errors")
        engine.recall("What's broken?", context="debugging session")
    """
    from worldmodel.memory_engine import MemoryEngine

    engine = MemoryEngine(model_name)
    apply_swe_domains(engine)
    return engine

---
name: New function / capability proposal
about: Propose a new public function or module capability
title: ""
labels: enhancement
assignees: ""
---

**Which module does this belong in, and why**
See [docs/naming.md](../../docs/naming.md) for module boundaries. If none of
the existing modules fit, say so explicitly -- a new top-level module is a
bigger discussion than a new function in an existing one.

**Admission tier ([ADR-0006](../../docs/decisions/0006-admission-tiers.md))**
- [ ] Tier 1 (deterministic): cite the independent oracle (textbook, paper,
      or a mature library) that gives an expected result.
- [ ] Tier 2 (semantic convention): name two real, independent downstream
      consumers per [ADR-0004](../../docs/decisions/0004-consumer-driven-admission.md).
      A notebook example or a planned future project does not count.

**Proposed signature**

```python
def new_function(...) -> ...:
    ...
```

**What it must NOT do**
Confirm this doesn't require I/O, hidden state, a scheduler, or any of the
other boundaries in [AGENTS.md](../../AGENTS.md).

# Security Policy

## Scope

`quant-core` is a stateless computation library: no network access, no file
I/O, no database connections, no credential handling, and no code execution
of caller-supplied strings (see [AGENTS.md](AGENTS.md)). Its realistic attack
surface is therefore narrow -- mainly:

- a crafted input (shape, dtype, or value) causing a crash, hang, or resource
  exhaustion instead of a clean exception;
- a numerical result silently overflowing, underflowing, or masking an error
  in a way that could be mistaken for a valid result;
- a supply-chain issue in a declared dependency.

If you have found something in one of these categories, please report it
privately rather than as a public issue.

## Reporting a vulnerability

Please use
[GitHub's private vulnerability reporting](https://github.com/yuping322/quant-core/security/advisories/new)
for this repository. If that is not available to you, open an issue that
says only "security issue, requesting private contact" with no further
detail, and a maintainer will follow up for a private channel.

Please include:

- the affected function(s) and version/commit;
- a minimal reproducing input;
- the observed vs. expected behavior;
- your assessment of impact, if you have one.

## What to expect

This is a small project maintained on a best-effort basis, not a funded
security team with an SLA. We aim to acknowledge a report within a few days
and will keep you updated as we investigate. A confirmed issue will be fixed
and disclosed with credit (unless you prefer otherwise) once a fix is
available; please give us reasonable time to do that before any public
disclosure.

## Not a vulnerability report

General correctness bugs (wrong numeric output with no security implication)
should go through the normal
[issue tracker](https://github.com/yuping322/quant-core/issues) using the bug
report template instead -- see [CONTRIBUTING.md](CONTRIBUTING.md).

# Repository Guidance

## Scope

This repository contains reusable technical capabilities only. Do not add named investment strategies, production approvals, account policies, vendor credentials, business dashboards, or organization-specific workflow logic.

## Architecture

- Respect the dependency graph in `docs/architecture.md`.
- Cross-package use must go through public APIs and versioned contracts.
- Prefer pure functions and explicit context objects over global configuration.
- Time, units, currency, adjustment policy, and missing-data behavior must be explicit.
- Business policy belongs outside this repository.

## Changes

- Update the relevant domain design document before introducing a new public concept.
- Add contract, property, and replay tests in proportion to financial risk.
- Do not migrate old code verbatim. Port the smallest verified capability and preserve provenance.
- Do not commit market data, credentials, generated runs, caches, or build artifacts.


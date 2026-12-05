# OrbitForge

OrbitForge is a reproducible geospatial decision factory. It ingests evidence, builds versioned datasets, trains and evaluates candidate models, and releases only predictions with traceable scope and limitations.

The initial recipe is flood-observation support: identify areas that are likely to have surface water and flag places that need field inspection. It is deliberately **not** a road-passability system or an operational disaster-warning system.

## Why this is a ground-up build

This repository owns its code, schemas, fixtures, tests, build pipeline, and generated artifacts. Earlier experiments may inspire ideas—such as radar-derived features, synthetic terrain scenarios, and failure-oriented testing—but OrbitForge does not import their code, checkpoints, private data, or assumptions as dependencies.

Read the implementation blueprint in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

The final plan includes a space-themed Mission Control front page inspired by PlanetFactory's catalog/command/workspace interaction patterns, a judge-launchable run API, and a 12-hour parallel build schedule with three small-model workers and one larger coordinator. The first judge journey launches a flood replay, inspects evidence and measured blind spots, and downloads a traceable release decision.

This repository currently contains the plan. UI, runtime services, and acceptance checks described in it are implementation targets.

## First milestone

One command must replay a small checked-in fixture and produce:

1. a versioned evidence and dataset manifest;
2. a baseline prediction artifact;
3. spatial, temporal, and missing-source test cards; and
4. a release decision with lineage and stated limitations.

The same pipeline will be launchable from Mission Control, with persisted progress and evidence inspection. See the [parallel implementation task board](docs/BUILD_PLAN.md) for worker ownership, dependencies and integration gates.

## Collaboration

Please use issues for scoped work and pull requests for all changes. The architecture document contains the proposed repository layout, milestones, interfaces, and acceptance criteria.

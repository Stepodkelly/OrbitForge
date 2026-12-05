# Setup while the factory builds

## Needed for the first local demonstration

No external accounts or API keys. Install `uv` and Node.js 22 or newer. The Python environment and JavaScript dependencies are locked in this repository. The initial preset datasets are generated synthetic engineering fixtures. The generic CSV path accepts your own numeric features and binary target.

## Optional next integrations

| Item | When needed | What to prepare |
|---|---|---|
| OpenAI API access | Live brief interpretation or diagnostic agent proposals | An API project/key with funded usage and an agreed cost cap; configure securely, never paste keys in chat |
| Earth observation provider | Actual satellite scenes | Provider account/credentials, pilot region/date, source license, accessible scene assets |
| Reviewed labels | Real performance validation | Independent dated labels, event IDs, provenance and permission to use them |
| Deployment account | Public URL | A host supporting Python, one service process and persistent disk; do not use ephemeral disk for registry/artifacts |
| Teammate GitHub usernames | Direct write access | Send usernames to repository owner for collaborator invites; public viewing/cloning needs no invite |

The current implementation does not consume any optional keys. The first demo must continue to work without them. Any later live integration needs its own checked source adapter and test evidence.

## Reusable factory boundary

An app built afterward can consume a run's result manifest and exported model artifacts. The factory UI defines missions, trains candidates, verifies them and records decisions; it does not require a downstream app to exist.

`examples/custom-classifier.csv` is a synthetic numeric classification fixture created for this repository. Its `outcome` column is a toy threshold rule. It validates the generic factory path, not an environmental prediction claim.

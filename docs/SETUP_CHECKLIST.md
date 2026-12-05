# Setup while the factory builds

## Needed for the first local demonstration

Install `uv` and Node.js 22 or newer. Dependencies are locked. Public Sen1Floods11 radar/hand-label data needs internet access and up to 64 MiB per bounded source fetch; no provider account/key. Fixtures and Custom CSV work offline. Allow persistent disk for registry, source cache and artifacts.

## Optional next integrations

| Item | When needed | What to prepare |
|---|---|---|
| OpenAI API access | Live brief interpretation or diagnostic agent proposals | An API project/key with funded usage and an agreed cost cap; configure securely, never paste keys in chat |
| Additional earth-observation provider | Sources beyond the implemented public radar benchmark | Provider account/credentials if required, pilot region/date, source license, accessible scene assets |
| Reviewed labels | Real performance validation | Independent dated labels, event IDs, provenance and permission to use them |
| Deployment account | Public URL | A host supporting Python, one service process and persistent disk; do not use ephemeral disk for registry/artifacts |
| Teammate GitHub usernames | Direct write access | Send usernames to repository owner for collaborator invites; public viewing/cloning needs no invite |

## Configure the optional live agent team

For local development, `uv run python serve.py` loads `.env.local` from the repository root. Set server credentials there with file permissions `0600`, or set them in the environment of the process that launches the server. Existing process environment variables take precedence. The file is ignored by Git. Restart the server after adding credentials when no run is active. Use service secrets for hosted deployments.

Optional model ID variables: `ORBITFORGE_SMALL_MODEL` (default `gpt-4.1-mini`) and `ORBITFORGE_SYNTHESIS_MODEL` (default `gpt-4.1`). Use models the API project can access. Integration presence means configured, not a verified API response. HTTP 401/403/429, unavailable models, schema refusals/incomplete responses and timeouts appear explicitly; no fake live trace is generated. Provider errors omit response bodies and credentials.

The brief's **Ask AI coordinator** action makes one bounded planning call. For a public benchmark run, enable live investigation to allow at most three parallel small-model proposal calls and one larger synthesis call. Each call caps output at 1,200 tokens with a 45-second timeout, `store:false`, and strict schema validation. Calls send a bounded brief or aggregate development metrics/features and measured cards, not uploaded raw data or evaluation rows. Model summaries are advisory; numerical metrics and release gates remain deterministic code.

## Optional neural accelerator

Run `uv sync --locked --extra dev --extra compute --python 3.12`, then choose PyTorch in the mission form. Auto detection checks CUDA, then Apple MPS, then CPU. An explicit unavailable accelerator is reported as unavailable and the candidate fails visibly. CPU sklearn MLP remains the dependency-light default. `/api/v1/compute` reports actual available backends; no cloud GPU jobs are provisioned.

## Reusable factory boundary

An app built afterward can consume a run's result manifest and exported model artifacts. The factory UI defines missions, trains candidates, verifies them and records decisions; it does not require a downstream app to exist.

`examples/custom-classifier.csv` is a synthetic numeric classification fixture created for this repository. Its `outcome` column is a toy threshold rule. It validates the generic factory path, not an environmental prediction claim.

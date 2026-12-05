# Setup while the factory builds

## Needed for the first local demonstration

Install `uv` and Node.js 22 or newer. Dependencies are locked. Public Sen1Floods11 radar/hand-label data needs internet access and up to 64 MiB per bounded source fetch; no provider account/key. Fixtures and Custom CSV work offline. Allow persistent disk for registry, source cache and artifacts.

## Optional next integrations

| Item | When needed | What to prepare |
|---|---|---|
| Shisa API access | Cheap live planning, training-design recommendations and development diagnostics | A Shisa key; configure as `SHISA_API_KEY` in the server process |
| OpenAI API access | Senior training shortlist selection and measured-card synthesis | An API project/key with funded usage and an agreed cost cap; configure as `OPENAI_API_KEY` in the server process |
| Additional earth-observation provider | Sources beyond the implemented public radar benchmark | Provider account/credentials if required, pilot region/date, source license, accessible scene assets |
| Reviewed labels | Real performance validation | Independent dated labels, event IDs, provenance and permission to use them |
| Deployment account | Public URL | A host supporting Python, one service process and persistent disk; do not use ephemeral disk for registry/artifacts |
| Teammate GitHub usernames | Direct write access | Send usernames to repository owner for collaborator invites; public viewing/cloning needs no invite |

## Configure optional live model providers

For local development, `uv run python serve.py` loads `.env.local` from the repository root. Set server credentials there with file permissions `0600`, or set them in the environment of the process that launches the server. Existing process environment variables take precedence. The file is ignored by Git. Restart the server after adding credentials when no run is active. Use the host's secret manager for hosted deployments. Never paste keys into the browser or chat.

Example local setup (replace the placeholders in your private `.env.local`; do not commit the file):

```dotenv
SHISA_API_KEY=your-Shisa-key
OPENAI_API_KEY=your-OpenAI-key
# Optional model overrides:
ORBITFORGE_SHISA_MODEL=deepseek-v4.1-flash-1017
ORBITFORGE_SYNTHESIS_MODEL=gpt-6.2-astra
```

`ORBITFORGE_SHISA_MODEL` defaults to `deepseek-v4.1-flash-1017`; OpenAI's senior model defaults to `gpt-6.2-astra`. OpenAI-only installations remain supported: `ORBITFORGE_SMALL_MODEL` selects their cheap model (default `gpt-4.1-mini`). If Shisa is configured, it is selected for cheap calls; Shisa failures never silently fall back to OpenAI. `OPENAI_API_KEY` is used for senior selection and synthesis. A Shisa-only run can record recommendations, but it does not apply a shortlist without the OpenAI senior selector.

After restarting the server, inspect `GET /api/v1/integrations` or the dashboard's Integrations panel. It reports credential presence only, never API validity or secret values. It also reports whether the current backend process is local or has the Hugging Face Space `SPACE_ID` environment flag; local execution does not require an HF token or hosted sync.

The brief's **Ask AI coordinator** action makes one bounded cheap-model planning call. A live run is capped at six cheap calls (three parallel pre-training design recommendations and up to three parallel development-set diagnostic proposals) plus two OpenAI senior calls (one bounded candidate-shortlist decision and one evidence synthesis). Every request caps output at 1,200 tokens and has a 45-second timeout. OpenAI Responses calls set `store:false`; Shisa uses its official OpenAI-compatible chat-completions endpoint. Both have pinned HTTPS hostnames and redirect following disabled. Responses undergo local Pydantic validation and allowlist checks. Shisa's structured JSON response is validated locally against the Pydantic schema; invalid outputs fail visibly. Planning gets a bounded brief, design gets mission metadata and the user-selected model budget, diagnostics use aggregate development-only summaries, and synthesis gets measured cards. No uploaded raw records or evaluation rows are sent. Model suggestions are advisory; the deterministic baseline, trainer, metrics and release gates remain authoritative.

## Optional neural accelerator

Run `uv sync --locked --extra dev --extra compute --python 3.12`, then choose PyTorch in the mission form. Auto detection checks CUDA, then Apple MPS, then CPU. An explicit unavailable accelerator is reported as unavailable and the candidate fails visibly. CPU sklearn MLP remains the dependency-light default. `/api/v1/compute` reports actual available backends; no cloud GPU jobs are provisioned.

## Reusable factory boundary

An app built afterward can consume a run's result manifest and exported model artifacts. The factory UI defines missions, trains candidates, verifies them and records decisions; it does not require a downstream app to exist.

`examples/custom-classifier.csv` is a synthetic numeric classification fixture created for this repository. Its `outcome` column is a toy threshold rule. It validates the generic factory path, not an environmental prediction claim.

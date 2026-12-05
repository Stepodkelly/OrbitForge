import { useEffect, useState, type FormEvent } from "react";
import type { CoordinatorRequest, Project } from "./project-contract";
import "./coordinator-panel.css";

type Props = {
  project: Project;
  onUpdated: (project: Project) => void;
  onConfigure: () => void;
};
type Integration = {
  id: string;
  name: string;
  status: string;
  environment_variable: string;
  required: boolean;
  description: string;
};
type IntegrationsResponse = { integrations: Integration[] };

const API = "/api/v1";

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = body?.detail;
    throw new Error(
      detail?.message || detail || `Request failed (${response.status})`,
    );
  }
  return body as T;
}

function RequestCard({
  request,
  onUpdated,
  onConfigure,
}: {
  request: CoordinatorRequest;
  onUpdated: (project: Project) => void;
  onConfigure: () => void;
}) {
  const [choice, setChoice] = useState(request.answer?.option_id ?? "");
  const [note, setNote] = useState(request.answer?.note ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const selected = request.options.find((option) => option.id === choice);
  const isConfigureAction =
    request.kind === "dataset" && choice === "configure-dataset";

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!selected) return;
    setError("");
    if (isConfigureAction) {
      onConfigure();
      return;
    }
    setBusy(true);
    try {
      const project = await api<Project>(
        `/projects/${encodeURIComponent(request.project_id)}/requests/${encodeURIComponent(request.id)}/answer`,
        {
          method: "POST",
          body: JSON.stringify({
            option_id: choice,
            note: note.trim() || undefined,
          }),
        },
      );
      onUpdated(project);
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Could not save this decision.",
      );
    } finally {
      setBusy(false);
    }
  }

  const resolved = request.status === "resolved";
  return (
    <article
      className={`coordinator-card ${resolved ? "is-resolved" : "is-pending"}`}
    >
      <header className="coordinator-card-head">
        <div className="coordinator-card-labels">
          <span
            className={`coordinator-pill ${request.required ? "required" : "optional"}`}
          >
            {request.required ? "Required" : "Optional"}
          </span>
          <span className="coordinator-stage">
            {request.stage_id.replaceAll("_", " ")}
          </span>
        </div>
        <span className={`coordinator-state ${resolved ? "done" : "waiting"}`}>
          <i aria-hidden="true" />
          {resolved ? "Recorded" : "Needs a decision"}
        </span>
      </header>
      <div className="coordinator-card-copy">
        <h3>{request.title}</h3>
        <p>{request.description}</p>
      </div>
      {resolved && request.answer ? (
        <div className="coordinator-answer" aria-label="Saved answer">
          <span className="coordinator-answer-mark" aria-hidden="true">
            ✓
          </span>
          <div>
            <strong>
              {request.options.find(
                (option) => option.id === request.answer?.option_id,
              )?.label ?? request.answer.option_id}
            </strong>
            {request.answer.note && <p>{request.answer.note}</p>}
            <small>
              Saved{" "}
              {request.resolved_at
                ? new Date(request.resolved_at).toLocaleString()
                : ""}
            </small>
          </div>
        </div>
      ) : (
        <form onSubmit={submit}>
          <fieldset className="coordinator-options" disabled={busy}>
            <legend className="sr-only">
              Choose an answer for {request.title}
            </legend>
            {request.options.map((option) => (
              <label
                className={`coordinator-option ${choice === option.id ? "selected" : ""}`}
                key={option.id}
              >
                <input
                  type="radio"
                  name={`answer-${request.id}`}
                  value={option.id}
                  checked={choice === option.id}
                  onChange={() => setChoice(option.id)}
                />
                <span className="coordinator-radio" aria-hidden="true" />
                <span className="coordinator-option-text">
                  <strong>{option.label}</strong>
                  <small>{option.description}</small>
                </span>
              </label>
            ))}
          </fieldset>
          <label
            className="coordinator-note-label"
            htmlFor={`note-${request.id}`}
          >
            Note <span>optional · 1,000 characters max</span>
          </label>
          <textarea
            id={`note-${request.id}`}
            value={note}
            maxLength={1000}
            rows={2}
            onChange={(event) => setNote(event.target.value)}
            placeholder="Add context for the project record…"
            disabled={busy}
          />
          {error && (
            <p className="coordinator-error" role="alert">
              {error}
            </p>
          )}
          <div className="coordinator-submit-row">
            <span className="coordinator-char-count">{note.length}/1000</span>
            <button
              className="coordinator-submit"
              type="submit"
              disabled={!selected || busy}
            >
              {busy ? (
                <>
                  <span className="coordinator-spinner" aria-hidden="true" />
                  Saving…
                </>
              ) : isConfigureAction ? (
                "Open dataset setup"
              ) : (
                "Save decision"
              )}
            </button>
          </div>
          {isConfigureAction && (
            <p className="coordinator-action-note">
              This opens dataset setup. The request stays open until a valid
              dataset configuration is saved.
            </p>
          )}
        </form>
      )}
    </article>
  );
}

export default function CoordinatorPanel({
  project,
  onUpdated,
  onConfigure,
}: Props) {
  const [integrations, setIntegrations] = useState<Integration[]>([]);
  const [integrationError, setIntegrationError] = useState("");
  const [checkpointOpen, setCheckpointOpen] = useState(false);
  const [checkpointStage, setCheckpointStage] = useState<"train" | "release">(
    "train",
  );
  const [checkpointRequired, setCheckpointRequired] = useState(false);
  const [checkpointBusy, setCheckpointBusy] = useState(false);
  const [checkpointError, setCheckpointError] = useState("");

  useEffect(() => {
    let active = true;
    api<IntegrationsResponse>("/integrations")
      .then((body) => {
        if (active) setIntegrations(body.integrations ?? []);
      })
      .catch((cause) => {
        if (active)
          setIntegrationError(
            cause instanceof Error
              ? cause.message
              : "Integration status is unavailable.",
          );
      });
    return () => {
      active = false;
    };
  }, []);

  async function createCheckpoint(event: FormEvent) {
    event.preventDefault();
    setCheckpointBusy(true);
    setCheckpointError("");
    try {
      const updated = await api<Project>(
        `/projects/${encodeURIComponent(project.project_id)}/requests`,
        {
          method: "POST",
          body: JSON.stringify({
            title: `${checkpointRequired ? "Required" : "Optional"} ${checkpointStage === "train" ? "training" : "release"} checkpoint`,
            description: checkpointRequired
              ? `Applies to the next run that reaches ${checkpointStage === "train" ? "training" : "release"}. The worker pauses at this stage until you save an answer; either answer resumes the run.`
              : `Applies to the next run that reaches ${checkpointStage === "train" ? "training" : "release"}. This optional checkpoint records a preference and never pauses the run.`,
            stage_id: checkpointStage,
            required: checkpointRequired,
            kind: "review",
            options: checkpointRequired
              ? [
                  {
                    id: "continue",
                    label: "Continue frozen plan",
                    description:
                      "Continue the frozen plan. Saving this answer resumes the paused run.",
                  },
                  {
                    id: "review",
                    label: "Review",
                    description:
                      "Resume the run and record that this stage needs review.",
                  },
                ]
              : [
                  {
                    id: "continue",
                    label: "Continue",
                    description: "Proceed with the current plan.",
                  },
                  {
                    id: "hold",
                    label: "Hold",
                    description:
                      "Record a preference to hold; this optional request does not block execution.",
                  },
                  {
                    id: "review",
                    label: "Review",
                    description:
                      "Record that a person should review the stage output.",
                  },
                ],
          }),
        },
      );
      onUpdated(updated);
      setCheckpointOpen(false);
    } catch (cause) {
      setCheckpointError(
        cause instanceof Error
          ? cause.message
          : "Could not create the checkpoint.",
      );
    } finally {
      setCheckpointBusy(false);
    }
  }

  const pending = project.requests.filter(
    (request) => request.status === "pending",
  );
  const history = project.requests.filter(
    (request) => request.status === "resolved",
  );
  return (
    <section className="coordinator-panel" aria-labelledby="coordinator-title">
      <div className="coordinator-heading">
        <div>
          <p className="coordinator-eyebrow">PROJECT COORDINATOR</p>
          <h2 id="coordinator-title">Decisions &amp; connections</h2>
          <p className="coordinator-intro">
            A rules-driven coordinator keeps choices and checkpoints with this
            project. No live AI calls are made.
          </p>
        </div>
        <button
          className="coordinator-add"
          type="button"
          onClick={() => setCheckpointOpen((open) => !open)}
        >
          <span aria-hidden="true">＋</span> Add checkpoint
        </button>
      </div>

      {checkpointOpen && (
        <form className="coordinator-checkpoint" onSubmit={createCheckpoint}>
          <div className="checkpoint-intro">
            <strong>Create a stage checkpoint</strong>
            <p>
              It applies to the next run that reaches the selected stage. The
              runtime is sequential.
            </p>
          </div>
          <label>
            Dependent stage
            <select
              value={checkpointStage}
              onChange={(event) =>
                setCheckpointStage(event.target.value as "train" | "release")
              }
            >
              <option value="train">Training</option>
              <option value="release">Release</option>
            </select>
          </label>
          <label className="checkpoint-required">
            <input
              type="checkbox"
              checked={checkpointRequired}
              onChange={(event) => setCheckpointRequired(event.target.checked)}
            />
            <span>
              <strong>Pause the dependent stage until I answer</strong>
              <small>
                Required requests pause the worker at this stage. Saving
                Continue or Review resumes it; leaving this unanswered keeps it
                paused.
              </small>
            </span>
          </label>
          {checkpointError && (
            <p className="coordinator-error" role="alert">
              {checkpointError}
            </p>
          )}
          <div className="coordinator-checkpoint-actions">
            <button
              type="button"
              className="coordinator-quiet"
              onClick={() => setCheckpointOpen(false)}
              disabled={checkpointBusy}
            >
              Cancel
            </button>
            <button
              className="coordinator-submit"
              type="submit"
              disabled={checkpointBusy}
            >
              {checkpointBusy ? "Creating…" : "Create checkpoint"}
            </button>
          </div>
        </form>
      )}

      <div className="coordinator-section-title">
        <span>Open decisions</span>
        <small>{pending.length}</small>
      </div>
      {pending.length ? (
        <div className="coordinator-list">
          {pending.map((request) => (
            <RequestCard
              key={request.id}
              request={request}
              onUpdated={onUpdated}
              onConfigure={onConfigure}
            />
          ))}
        </div>
      ) : (
        <div className="coordinator-empty">
          <span aria-hidden="true">✦</span>
          <div>
            <strong>Nothing waiting on you</strong>
            <p>
              New required choices and optional review checkpoints will appear
              here.
            </p>
          </div>
        </div>
      )}

      <div className="coordinator-lower-grid">
        <section
          className="coordinator-integrations"
          aria-labelledby="integrations-title"
        >
          <div className="coordinator-section-title">
            <span id="integrations-title">Integrations</span>
            <small>status only</small>
          </div>
          <p className="coordinator-subcopy">
            Live adapters are not active in this build. Credentials stay on the
            server; this panel never asks for keys.
          </p>
          {integrationError ? (
            <p className="coordinator-error" role="status">
              {integrationError}
            </p>
          ) : integrations.length ? (
            <ul className="integration-list">
              {integrations.map((integration) => (
                <li key={integration.id}>
                  <span className="integration-dot idle" aria-hidden="true" />
                  <div>
                    <strong>{integration.name}</strong>
                    <small>{integration.description}</small>
                  </div>
                  <span className="integration-status">
                    {integration.status}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="coordinator-subcopy">
              Checking server integration status…
            </p>
          )}
        </section>

        <section
          className="coordinator-history"
          aria-labelledby="history-title"
        >
          <div className="coordinator-section-title">
            <span id="history-title">Resolved history</span>
            <small>{history.length}</small>
          </div>
          {history.length ? (
            <ul className="history-list">
              {[...history].reverse().map((request) => {
                const label =
                  request.options.find(
                    (option) => option.id === request.answer?.option_id,
                  )?.label ?? request.answer?.option_id;
                return (
                  <li key={request.id}>
                    <span className="history-check" aria-hidden="true">
                      ✓
                    </span>
                    <div>
                      <strong>{request.title}</strong>
                      <small>
                        {label}
                        {request.answer?.note
                          ? ` · ${request.answer.note}`
                          : ""}
                      </small>
                    </div>
                    <time>
                      {request.resolved_at
                        ? new Date(request.resolved_at).toLocaleDateString()
                        : ""}
                    </time>
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="coordinator-subcopy">
              Saved choices will stay attached to this project.
            </p>
          )}
        </section>
      </div>
    </section>
  );
}

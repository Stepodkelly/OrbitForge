import { useEffect, useState } from "react";

export default function LabelReview({ datasetId }: { datasetId: string }) {
  const [source, setSource] = useState("");
  const [license, setLicense] = useState("");
  const [reviewer, setReviewer] = useState("");
  const [method, setMethod] = useState("");
  const [checked, setChecked] = useState(false);
  const [status, setStatus] = useState("unreviewed");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    setStatus("unreviewed");
    setChecked(false);
    fetch(`/api/v1/datasets/${datasetId}`)
      .then((r) => r.json())
      .then((d) => {
        setStatus(d.label_review?.status || "unreviewed");
      })
      .catch(() => {});
  }, [datasetId]);
  async function save() {
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`/api/v1/datasets/${datasetId}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source,
          license,
          reviewer,
          method,
          attestation:
            "I reviewed label provenance; this is not independent operational validation",
        }),
      });
      const data = await response.json();
      if (!response.ok)
        throw new Error(data.detail?.message || "Review could not be saved");
      setStatus(data.label_review.status);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <details className="plan-preview">
      <summary>Label provenance review · {status.replaceAll("_", " ")}</summary>
      <p>
        Attach a human review to this dataset’s exact checksum. An attestation
        records who checked the labels and how; independent validation remains a
        separate requirement.
      </p>
      <div className="column-selects">
        <label className="field">
          Source / reference
          <input
            value={source}
            onChange={(e) => setSource(e.target.value)}
            maxLength={500}
          />
        </label>
        <label className="field">
          Data license
          <input
            value={license}
            onChange={(e) => setLicense(e.target.value)}
            maxLength={120}
          />
        </label>
        <label className="field">
          Reviewer
          <input
            value={reviewer}
            onChange={(e) => setReviewer(e.target.value)}
            maxLength={120}
          />
        </label>
      </div>
      <label className="field">
        Review method
        <textarea
          value={method}
          onChange={(e) => setMethod(e.target.value)}
          maxLength={1000}
        />
      </label>
      <label style={{ display: "flex", gap: 8, alignItems: "center" }}>
        <input
          type="checkbox"
          checked={checked}
          onChange={(e) => setChecked(e.target.checked)}
        />
        I reviewed label provenance; this is not independent operational
        validation
      </label>
      <button
        type="button"
        className="button secondary"
        disabled={
          busy ||
          !checked ||
          source.trim().length < 3 ||
          license.trim().length < 2 ||
          reviewer.trim().length < 2 ||
          method.trim().length < 10
        }
        onClick={save}
      >
        {busy ? "Saving…" : "Record label review"}
      </button>
      {error && <p role="alert">{error}</p>}
    </details>
  );
}

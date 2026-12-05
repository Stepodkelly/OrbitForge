import type { ResultLike } from "./FactoryModules";
import type { RunRecord } from "./project-contract";

export function RoadRunReport({ run, result }: { run: RunRecord; result: ResultLike | null }) {
  const released = run.status === "succeeded" && result?.release?.decision === "road_exposure_released";
  return (
    <section id="run-report" className="road-report" aria-labelledby="road-report-title">
      <span className="eyebrow">ASSESSMENT / RUN REPORT</span>
      <h2 id="road-report-title">{released ? "Road exposure released" : result ? "Road exposure withheld" : "March road exposure"}</h2>
      <p>{result?.release?.reason || run.error || "Follow the workflow above as the factory assesses the March observation window."}</p>
      <code>{run.run_id}</code>
      {!!result?.test_cards?.length && (
        <ul className="road-checks">
          {result.test_cards.map(card => (
            <li key={card.id} data-status={card.status}>
              <small>{card.status.toUpperCase()}</small>
              <strong>{card.name}</strong>
              <p>{card.detail}</p>
            </li>
          ))}
        </ul>
      )}
      {released && <a className="text-action" href={`/api/v1/runs/${encodeURIComponent(run.run_id)}/road-exposure`}>View road-exposure.json ↗</a>}
      {result?.release?.limitations?.map(note => <p key={note}>{note}</p>)}
    </section>
  );
}

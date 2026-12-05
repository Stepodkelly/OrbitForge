import type { ResultLike } from "./FactoryModules";
import { trainedRoadRecipe, type RunRecord } from "./project-contract";

export function RoadRunReport({ run, result }: { run: RunRecord; result: ResultLike | null }) {
  const released = run.status === "succeeded" && result?.release?.decision === "road_exposure_released";
  const trained = run.spec.recipe_id === trainedRoadRecipe;
  const winner = result?.models?.find(model => model.id === result?.release?.model_id);
  const comparison = result?.route_comparison;
  return (
    <section id="run-report" className="road-report" aria-labelledby="road-report-title">
      <span className="eyebrow">ASSESSMENT / RUN REPORT</span>
      <h2 id="road-report-title">{released ? "Road exposure released" : result ? "Road exposure withheld" : "March road exposure"}</h2>
      <p>{result?.release?.reason || run.error || "Follow the workflow above as the factory assesses the March observation window."}</p>
      <code>{run.run_id}</code>
      {trained && winner && <p>Selected detector · <a className="text-action" href={`/api/v1/runs/${run.run_id}/artifacts/${encodeURIComponent(winner.artifact)}`}>{winner.name} ↗</a></p>}
      {comparison && (
        <table className="road-route-table">
          <caption>March routes to Sinet Delta</caption>
          <thead><tr><th>Exposure source</th><th>Best</th><th>Strict</th></tr></thead>
          <tbody>{(["model", "reference"] as const).map(source => (
            <tr key={source}>
              <th scope="row">{source === "model" ? "Trained predictions" : "Observed reference"}</th>
              {(["best_available", "strict_clear"] as const).map(mode => {
                const route = comparison[source][mode];
                return <td key={mode}>{route.status === "route_found"
                  ? `${route.distance_meters.toLocaleString()} m · ${route.safety_class}`
                  : "No ground route"}</td>;
              })}
            </tr>
          ))}</tbody>
        </table>
      )}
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

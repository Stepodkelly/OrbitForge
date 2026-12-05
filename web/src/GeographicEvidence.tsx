import { useState } from "react";
import "./geographic-evidence.css";

type Cell = {
  id: string;
  lat: number;
  lon: number;
  target: number;
  prediction: number | null;
  split: string;
  evidence: string[];
};
export default function GeographicEvidence({
  cells,
  layer,
  onSelect,
  runId,
  artifacts,
}: {
  cells: Cell[];
  layer: string;
  onSelect: (id: string) => void;
  runId: string;
  artifacts: { filename: string }[];
}) {
  const events = [
    ...new Set(
      cells.flatMap((c) => c.evidence.filter((e) => e.startsWith("event:"))),
    ),
  ];
  const [chosen, setChosen] = useState("");
  const event = events.includes(chosen) ? chosen : events[0];
  const points = cells.filter((c) => c.evidence.includes(event));
  const minLon = Math.min(...points.map((c) => c.lon)),
    maxLon = Math.max(...points.map((c) => c.lon));
  const minLat = Math.min(...points.map((c) => c.lat)),
    maxLat = Math.max(...points.map((c) => c.lat));
  const previews = artifacts.filter((a) => a.filename.endsWith(".png"));
  return (
    <div className="geographic-evidence">
      <div className="geo-heading">
        <b>Georeferenced radar evidence</b>
        <span>EPSG:4326 · measured coordinates</span>
      </div>
      <div className="geo-event-tabs">
        {events.map((e) => (
          <button
            key={e}
            className={e === event ? "on" : ""}
            onClick={() => setChosen(e)}
          >
            {e.replace("event:", "")}
          </button>
        ))}
      </div>
      <svg
        viewBox="0 0 600 340"
        role="img"
        aria-label="Geographic sample coordinates for selected flood event"
      >
        <rect
          x="35"
          y="20"
          width="535"
          height="270"
          rx="8"
          fill="#07182b"
          stroke="#264668"
        />
        {[0, 1, 2, 3, 4].map((n) => (
          <g key={n} stroke="#29435c" strokeWidth=".5">
            <path d={`M35 ${20 + n * 67.5}H570`} />
            <path d={`M${35 + n * 133.75} 20V290`} />
          </g>
        ))}
        {points.map((c) => {
          const v =
            layer === "prediction"
              ? c.prediction
              : layer === "target"
                ? c.target
                : 1;
          return (
            <circle
              key={c.id}
              cx={45 + ((c.lon - minLon) / (maxLon - minLon || 1)) * 515}
              cy={280 - ((c.lat - minLat) / (maxLat - minLat || 1)) * 250}
              r="3.6"
              fill={
                v === null
                  ? "#63718a"
                  : `hsl(${205 - (v || 0) * 40} 85% ${30 + (v || 0) * 40}%)`
              }
              stroke={c.split === "evaluation" ? "#c9f8ff" : "none"}
              onClick={() => onSelect(c.id)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") onSelect(c.id);
              }}
              aria-label={`${c.id}: latitude ${c.lat.toFixed(5)}, longitude ${c.lon.toFixed(5)}, ${layer} ${v ?? "unscored"}`}
            >
              <title>
                {c.id} · {c.split} · {v ?? "unscored"}
              </title>
            </circle>
          );
        })}
        <text x="35" y="313" fill="#b6c9dc" fontSize="11">
          {minLon.toFixed(5)}° E
        </text>
        <text x="475" y="313" fill="#b6c9dc" fontSize="11">
          {maxLon.toFixed(5)}° E
        </text>
        <text x="40" y="13" fill="#b6c9dc" fontSize="10">
          Latitude {minLat.toFixed(5)}° to {maxLat.toFixed(5)}° ·{" "}
          {points.length} labelled samples
        </text>
      </svg>
      <p className="geo-caption">
        Real pixel coordinates, grouped by source event. Outlined points belong
        to evaluation. Unsampled pixels appear in the raster outputs below.
      </p>
      <div className="geo-previews">
        {previews.map((a) => (
          <figure key={a.filename}>
            <img
              src={`/api/v1/runs/${runId}/artifacts/${a.filename}`}
              alt={`Evaluation water probability raster ${a.filename}`}
              loading="lazy"
            />
            <figcaption>
              {a.filename.replace(".png", "").replaceAll("-", " ")}
            </figcaption>
          </figure>
        ))}
      </div>
      <div className="geo-downloads">
        {artifacts
          .filter((a) => /\.(tif|geojson)$/.test(a.filename))
          .map((a) => (
            <a
              key={a.filename}
              href={`/api/v1/runs/${runId}/artifacts/${a.filename}`}
              download
            >
              {a.filename} ↗
            </a>
          ))}
      </div>
    </div>
  );
}

import { useEffect, useState } from "react";
import "./space-backdrop.css";

const STAR_COUNT = 42;

export default function SpaceBackdrop() {
  const [paused, setPaused] = useState(false);
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => {
      setReduced(query.matches);
      setPaused(query.matches);
    };
    update();
    query.addEventListener?.("change", update);
    return () => query.removeEventListener?.("change", update);
  }, []);

  return (
    <>
      <div
        className={`space-backdrop ${paused ? "is-paused" : ""}`}
        aria-hidden="true"
      >
        <div className="space-nebula nebula-one" />
        <div className="space-nebula nebula-two" />
        <div className="space-starfield" aria-hidden="true">
          {Array.from({ length: STAR_COUNT }, (_, index) => (
            <i
              key={index}
              className={`space-star star-${index % 4}`}
              style={
                {
                  "--star-x": `${(index * 47 + 8) % 100}%`,
                  "--star-y": `${(index * 71 + 12) % 100}%`,
                  "--star-delay": `${(index % 13) * -0.47}s`,
                  "--star-duration": `${2.4 + (index % 5) * 0.55}s`,
                } as React.CSSProperties
              }
            />
          ))}
        </div>
        <div className="shooting-stars" aria-hidden="true">
          <i className="shooting-star shot-one" />
          <i className="shooting-star shot-two" />
          <i className="shooting-star shot-three" />
        </div>
      </div>
      <button
        type="button"
        className="motion-toggle"
        aria-label={
          reduced
            ? "Motion paused by reduced-motion preference"
            : paused
              ? "Resume decorative motion"
              : "Pause decorative motion"
        }
        aria-pressed={paused || reduced}
        title={
          reduced
            ? "Motion is paused by your reduced-motion preference"
            : undefined
        }
        disabled={reduced}
        onClick={() => setPaused((value) => !value)}
      >
        <span className="motion-toggle-icon" aria-hidden="true">
          {paused || reduced ? "▶" : "Ⅱ"}
        </span>
        <span>
          {reduced
            ? "Reduced motion"
            : paused
              ? "Resume motion"
              : "Pause motion"}
        </span>
      </button>
    </>
  );
}

import { activeModuleId, type RunLike, type EventLike } from "./FactoryModules";

const modules = [
  ["planning", "Planning"],
  ["evidence", "Evidence"],
  ["datasets", "Datasets"],
  ["training", "Training"],
  ["testing", "Testing"],
  ["release", "Release"],
] as const;

export default function ModuleNavigation({
  run,
  events,
  selected,
  onSelect,
}: {
  run: RunLike | null;
  events: EventLike[];
  selected: string;
  onSelect: (id: string) => void;
}) {
  const active = activeModuleId(run, events);
  return (
    <nav
      className="module-navigation"
      aria-label="Factory workspaces"
      data-state={run?.status}
    >
      {modules.map(([id, label]) => (
        <button
          type="button"
          key={id}
          className={`${selected === id ? "is-selected" : ""} ${active === id ? "is-active" : ""}`}
          aria-current={selected === id ? "page" : undefined}
          aria-label={`${label} workspace${active === id ? ", current stage" : ""}`}
          onClick={() => onSelect(id)}
        >
          <i aria-hidden="true">
            {active === id && run?.status === "failed"
              ? "!"
              : active === id && run?.status === "waiting_for_input"
                ? "Ⅱ"
                : ""}
          </i>
          {label}
        </button>
      ))}
    </nav>
  );
}

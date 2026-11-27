import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import "./styles.css";
import { api } from "./lib/api";
import { useAsync } from "./lib/util";
import Overview from "./pages/Overview";
import Viewer from "./pages/Viewer";
import ActionAnalysis from "./pages/ActionAnalysis";
import Benchmark from "./pages/Benchmark";
import Review from "./pages/Review";
import Reports from "./pages/Reports";

const NAV = [
  { to: "/", label: "Research Overview", icon: "M3 12h4l3-8 4 16 3-8h4" },
  { to: "/viewer", label: "Simulation Viewer", icon: "M4 6h16v12H4z M10 9l5 3-5 3z" },
  { to: "/actions", label: "Action Analysis", icon: "M4 18l5-6 4 3 7-9" },
  { to: "/benchmark", label: "Benchmark Explorer", icon: "M5 20V10 M12 20V4 M19 20v-7" },
  { to: "/review", label: "Failure Review", icon: "M12 3l9 16H3z M12 10v4 M12 17v.5" },
  { to: "/reports", label: "Research Reports", icon: "M6 3h9l4 4v14H6z M9 12h7 M9 16h7" },
];

function Shell() {
  const health = useAsync(() => api.health(), []);
  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden>
            <rect width="32" height="32" rx="6" fill="#233a5e" />
            <path d="M7 21 L13 12 L18 18 L25 9" stroke="#fff" strokeWidth="2.6" fill="none" strokeLinecap="round" />
          </svg>
          <div>
            <div className="brand-name">SurgOS</div>
            <div className="brand-sub">world-model reliability</div>
          </div>
        </div>
        <nav>
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.to === "/"} className={({ isActive }) => (isActive ? "active" : "")}>
              <svg width="16" height="16" viewBox="0 0 24 24" aria-hidden>
                <path d={n.icon} fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" />
              </svg>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div>Research software · non-clinical</div>
          <div className="muted">
            {health.data ? `v${health.data.version} · ${health.data.n_runs} runs` : health.error ? "API unreachable" : "…"}
          </div>
          <div className="muted small">Extends NVIDIA Cosmos-H-Surgical-Simulator evaluation (Apache-2.0)</div>
        </div>
      </aside>
      <main className="content">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/viewer" element={<Viewer />} />
          <Route path="/actions" element={<ActionAnalysis />} />
          <Route path="/benchmark" element={<Benchmark />} />
          <Route path="/review" element={<Review />} />
          <Route path="/reports" element={<Reports />} />
        </Routes>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <Shell />
    </BrowserRouter>
  </StrictMode>,
);

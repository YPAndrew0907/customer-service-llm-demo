import React from "react";
import { createRoot } from "react-dom/client";
import "katex/dist/katex.min.css";
import App from "./app/App";
import Gallery from "./dev/Gallery";
import Compare from "./compare/Compare";
import "./styles.css";

// The page is App. ?compare=1 and ?gallery=1 open their pages when typed by hand; nothing links to them.
const query = new URLSearchParams(window.location.search);
const showGallery = query.get("gallery") === "1";
const showComparison = query.get("compare") === "1";

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    {showGallery ? <Gallery /> : showComparison ? <Compare /> : <App />}
  </React.StrictMode>,
);

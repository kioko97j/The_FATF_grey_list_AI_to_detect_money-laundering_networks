import React from "react";
import { createRoot } from "react-dom/client";
import "@fontsource/libre-caslon-text/400.css";
import "@fontsource/inter/400.css";
import "@fontsource/inter/600.css";
import "./style.css";
import App from "./App.jsx";

createRoot(document.getElementById("root")).render(<App />);

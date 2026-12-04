"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

export function SiteHeader() {
  const pathname = usePathname();
  const isBg = pathname === "/bg" || pathname.startsWith("/bg/");
  const prefix = isBg ? "/bg" : "";
  const languagePath = isBg ? (pathname.slice(3) || "/") : `/bg${pathname === "/" ? "" : pathname}`;
  const [dark, setDark] = useState(false);
  useEffect(() => {
    const stored = localStorage.getItem("rack-theme");
    const enabled = stored ? stored === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    setDark(enabled);
    document.documentElement.dataset.theme = enabled ? "dark" : "light";
    document.documentElement.lang = isBg ? "bg" : "en";
  }, [isBg]);
  function toggle() {
    const next = !dark;
    setDark(next);
    document.documentElement.dataset.theme = next ? "dark" : "light";
    localStorage.setItem("rack-theme", next ? "dark" : "light");
  }
  return (
    <header className="topbar">
      <Link className="brand" href={prefix || "/"}><span className="brand-mark" aria-hidden="true">R</span><span>RACK-KV</span></Link>
      <nav aria-label={isBg ? "Основна навигация" : "Primary navigation"}>
        <Link href={`${prefix}/docs/getting-started/`}>{isBg ? "Документация" : "Docs"}</Link>
        <Link href={`${prefix}/demo/`}>{isBg ? "Демонстрации" : "Demos"}</Link>
        <Link href={`${prefix}/benchmarks/`}>{isBg ? "Резултати" : "Benchmarks"}</Link>
        <a href="https://github.com/Nikola-Velikov/RACK_KV">GitHub</a>
      </nav>
      <Link className="language-switch" href={languagePath} hrefLang={isBg ? "en" : "bg"} lang={isBg ? "en" : "bg"}>{isBg ? "EN" : "БГ"}</Link>
      <button className="theme-toggle" onClick={toggle} aria-label={isBg ? `Превключване към ${dark ? "светла" : "тъмна"} тема` : `Switch to ${dark ? "light" : "dark"} theme`}>{dark ? "☀" : "◐"}</button>
    </header>
  );
}


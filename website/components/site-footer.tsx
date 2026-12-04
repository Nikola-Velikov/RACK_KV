"use client";

import { usePathname } from "next/navigation";

export function SiteFooter() {
  const pathname = usePathname();
  const isBg = pathname === "/bg" || pathname.startsWith("/bg/");
  return <footer className="site-footer" lang={isBg ? "bg" : "en"}>
    <div><strong>RACK-KV</strong><span>{isBg ? "Научна софтуерна библиотека" : "Scientific software library"}</span></div>
    <p>{isBg ? "Математическата гаранция е за локалния изход на вниманието. Качеството на модела и времето за изпълнение се измерват отделно." : "The mathematical guarantee is local to attention output. Model quality and runtime are measured separately."}</p>
  </footer>;
}

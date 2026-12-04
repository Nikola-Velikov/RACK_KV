"use client";

import Link from "next/link";
import { useState } from "react";
import { docMetadataBg, docMetadataEn } from "@/lib/docs-meta";
import type { Locale } from "@/lib/docs";

export function DocSearch({ locale = "en" }: { locale?: Locale }) {
  const docs = locale === "bg" ? docMetadataBg : docMetadataEn;
  const prefix = locale === "bg" ? "/bg" : "";
  const [query, setQuery] = useState("");
  const matches = query.trim() ? docs.filter((doc) => `${doc.title} ${doc.description}`.toLowerCase().includes(query.toLowerCase())) : [];
  return <div className="doc-search"><input aria-label={locale === "bg" ? "Търсене в документацията" : "Search documentation"} placeholder={locale === "bg" ? "Търсене" : "Search docs"} value={query} onChange={(event) => setQuery(event.target.value)} />{matches.length > 0 && <div className="search-results">{matches.map((doc) => <Link key={doc.slug} href={`${prefix}/docs/${doc.slug}/`} onClick={() => setQuery("")}><strong>{doc.title}</strong><span>{doc.description}</span></Link>)}</div>}</div>;
}


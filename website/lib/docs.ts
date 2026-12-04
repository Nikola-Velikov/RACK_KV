import fs from "node:fs";
import path from "node:path";
import { docMetadataBg, docMetadataEn } from "./docs-meta";

export type Locale = "en" | "bg";
export const docs = docMetadataEn;
export function getDocs(locale: Locale) { return locale === "bg" ? docMetadataBg : docMetadataEn; }

export type DocSlug = (typeof docs)[number]["slug"];

function headingId(title: string) {
  return title.toLowerCase().replace(/[`*_]/g, "").replace(/[^\p{Letter}\p{Number}]+/gu, "-").replace(/(^-|-$)/g, "");
}

export function getDoc(slug: string, locale: Locale = "en") {
  const localizedDocs = getDocs(locale);
  const metadata = localizedDocs.find((doc) => doc.slug === slug);
  if (!metadata) return null;
  const source = fs.readFileSync(path.join(process.cwd(), "content", "docs", ...(locale === "bg" ? ["bg"] : []), `${slug}.mdx`), "utf8");
  const headings = [...source.matchAll(/^##\s+(.+)$/gm)].map((match) => ({
    title: match[1].replace(/[`*_]/g, ""),
    id: headingId(match[1]),
  }));
  return { ...metadata, source, headings };
}

export function getEvidence() {
  return JSON.parse(fs.readFileSync(path.join(process.cwd(), "..", "benchmarks", "data", "evidence.json"), "utf8"));
}


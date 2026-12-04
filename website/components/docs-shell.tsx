import Link from "next/link";
import { getDocs, type Locale } from "@/lib/docs";
import { DocSearch } from "./doc-search";

export function DocsShell({ active, headings, children, locale = "en" }: { active: string; headings: { id: string; title: string }[]; children: React.ReactNode; locale?: Locale }) {
  const docs = getDocs(locale);
  const prefix = locale === "bg" ? "/bg" : "";
  const sections = [...new Set(docs.map((doc) => doc.section))];
  return <div className="docs-grid">
    <aside className="docs-sidebar"><DocSearch locale={locale} />{sections.map((section) => <div key={section}><h2>{section}</h2>{docs.filter((doc) => doc.section === section).map((doc) => <Link className={doc.slug === active ? "active" : ""} key={doc.slug} href={`${prefix}/docs/${doc.slug}/`}>{doc.title}</Link>)}</div>)}</aside>
    <main className="doc-content">{children}</main>
    <aside className="toc"><strong>{locale === "bg" ? "На тази страница" : "On this page"}</strong>{headings.map((heading) => <a key={heading.id} href={`#${heading.id}`}>{heading.title}</a>)}</aside>
  </div>;
}


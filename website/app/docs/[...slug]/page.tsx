import { notFound } from "next/navigation";
import { MDXRemote } from "next-mdx-remote/rsc";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeSlug from "rehype-slug";
import { CodeBlock } from "@/components/copy-code";
import { DocsShell } from "@/components/docs-shell";
import { docs, getDoc } from "@/lib/docs";

export function generateStaticParams() { return docs.map((doc) => ({ slug: [doc.slug] })); }

export default async function DocPage({ params }: { params: Promise<{ slug: string[] }> }) {
  const { slug } = await params;
  const doc = getDoc(slug.join("/"));
  if (!doc) notFound();
  return <DocsShell active={doc.slug} headings={doc.headings} locale="en"><article><div className="doc-eyebrow">{doc.section}</div><MDXRemote source={doc.source} components={{ pre: CodeBlock }} options={{ mdxOptions: { remarkPlugins: [remarkMath], rehypePlugins: [rehypeSlug, rehypeKatex] } }} /></article></DocsShell>;
}


import type { Metadata } from "next";
import { ScientificLab } from "@/components/lab";

export const metadata: Metadata = { title: "Scientific demos" };
export default function DemoPage() { return <main className="shell demo-page"><div className="page-intro"><div className="kicker">Interactive laboratory</div><h1>Follow the decision from cache bytes to proof.</h1><p>These deterministic browser tools expose the structure of RACK-KV. Synthetic geometry is labeled; measured results appear only on the evidence page.</p></div><ScientificLab locale="en" /></main>; }


import type { Metadata } from "next";
import { BenchmarksPage } from "@/components/benchmarks-page";

export const metadata: Metadata = { title: "Benchmarks" };
export default function Benchmarks() { return <BenchmarksPage locale="en" />; }


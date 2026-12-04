import type { Metadata } from "next";
import { BenchmarksPage } from "@/components/benchmarks-page";

export const metadata: Metadata = { title: "Експериментални резултати" };
export default function BulgarianBenchmarks() { return <BenchmarksPage locale="bg" />; }

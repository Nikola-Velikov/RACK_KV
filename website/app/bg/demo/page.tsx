import type { Metadata } from "next";
import { ScientificLab } from "@/components/lab";

export const metadata: Metadata = { title: "Научни демонстрации" };
export default function BulgarianDemoPage() { return <main className="shell demo-page" lang="bg"><div className="page-intro"><div className="kicker">Интерактивна лаборатория</div><h1>Проследете решението от байтовете на кеша до доказателството.</h1><p>Тези детерминистични инструменти показват структурата на RACK-KV. Синтетичната геометрия е ясно означена, а измерените резултати се намират само в регистъра на доказателствата.</p></div><ScientificLab locale="bg" /></main>; }

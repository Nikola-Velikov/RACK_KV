import type { Metadata } from "next";
import { HomePage } from "@/components/home-page";

export const metadata: Metadata = {
  title: "RACK-KV на български",
  description: "Блокова компресия на KV кеша с пряк достъп и сертифицирано пропускане.",
};

export default function BulgarianHome() { return <HomePage locale="bg" />; }

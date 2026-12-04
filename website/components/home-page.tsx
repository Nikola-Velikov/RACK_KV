import Link from "next/link";
import { getEvidence } from "@/lib/docs";
import { CodeBlock } from "@/components/copy-code";

const quick = `from rack_kv import RACKKVConfig, optimize_model

config = RACKKVConfig(
    block_size=8,
    recent_window=16,
    certified=False,
)
model = optimize_model(model, config=config)`;

type Locale = "en" | "bg";

const copy = {
  en: {
    prefix: "",
    kicker: "Scientific Python · rigorous reference backend",
    title: "Random access for the long-context KV cache.",
    intro: "RACK-KV stores historical keys and values in independently decodable blocks, then uses query-dependent geometry and outward-rounded arithmetic to certify when attention contributions may be omitted.",
    start: "Get started", theorem: "Read the theorem", install: "Published on PyPI · install the core or Transformers extra",
    query: "query q", path: <>metadata first <b>→</b> certify <b>→</b> payload</>, omitted: "omitted", decode: "decode", exact: "exact", historical: "historical blocks", recent: "recent window",
    principles: [
      ["Compress locally", "Each block carries its own anchor, quantized residuals, scales and byte address. Decoding one block never requires its neighbors."],
      ["Bound before access", "Compact metadata bounds a block’s attention contribution. FP64 may reject; only MPFR with directed rounding may authorize omission."],
      ["Fail closed", "Missing metadata, numerical uncertainty or incomplete GQA evidence retains the payload. Physical omission requires all four mapped query heads."],
    ],
    integrationKicker: "Working integration", integrationTitle: "Use a real Transformers cache",
    integrationCopy: "With an already-loaded supported Llama model and tokenized inputs, the public adapter compresses persistent historical KV state and reconstructs it for the stock attention kernel. The certified research path remains explicitly separate from compression-only integration.",
    integrationLink: "Understand integration modes",
    scienceKicker: "Co-designed representation and proof", scienceTitle: "Six components, one auditable execution path",
    science: [
      ["Block-local codec", "First-token anchors and quantized residuals keep historical blocks independent."],
      ["Random access", "A byte index locates one serialized block without reconstructing a prefix."],
      ["Anisotropic geometry", "Dominant directions tighten the safe query-dependent logit cap."],
      ["Certified skipping", "Cumulative output perturbation is bounded with 256-bit MPFR arithmetic."],
      ["Combined guarantee", "Compression and skipping errors remain separate, then compose into one local bound."],
      ["GQA physical gate", "A shared payload is omitted only after unanimous authorization from its query-head group."],
    ],
    evidenceKicker: "Updated experimental evidence", evidenceTitle: "The new results are verified and scope-separated.",
    evidenceCopy: "The BAN presentation and its speaker notes are now an authoritative evidence source. Derived quantities retain their derivation and denominator.",
    storageLabel: "less serialized storage", storageScope: "91.8 → 56.2 kB · representative local test",
    physicalLabel: "less block reading and decoding", physicalScope: "updated ε = 0.10 experiment · normalized equivalent 2,170/6,240",
    qualityLabel: "certified Top-1 agreement", qualityScope: "all 32 layers · teacher-forced evaluation",
    evidenceNoteStrong: "Also reported: 23.14% lower total execution time.", evidenceNote: "Runtime, storage, block work and local error remain separate measurements; none is substituted for another.",
    evidenceLink: "Inspect results and provenance",
    toolsKicker: "Interactive laboratory", toolsTitle: "Inspect the mechanism", toolsCopy: "Calculate memory, rotate a synthetic query against anisotropic geometry, test cumulative block decisions, and see why GQA requires unanimity.", toolsLink: "Open scientific demos",
  },
  bg: {
    prefix: "/bg",
    kicker: "Научна Python библиотека · строг еталонен вариант",
    title: "Пряк достъп до KV кеша при дълъг контекст.",
    intro: "RACK-KV съхранява историческите ключове и стойности в независимо декодируеми блокове, а след това използва геометрия според заявката и аритметика с насочено закръгляване, за да сертифицира кога приносът на даден блок може да бъде пропуснат.",
    start: "Първи стъпки", theorem: "Прочетете теоремата", install: "Публикувано в PyPI · основен пакет или добавка Transformers",
    query: "заявка q", path: <>първо метаданни <b>→</b> сертификат <b>→</b> данни</>, omitted: "пропуснат", decode: "декодиране", exact: "точно", historical: "исторически блокове", recent: "точен скорошен прозорец",
    principles: [
      ["Локална компресия", "Всеки блок има собствена опора, квантувани остатъци, скали и байтов адрес. За декодирането му не са нужни съседните блокове."],
      ["Граница преди достъпа", "Компактните метаданни ограничават приноса на блока към вниманието. FP64 може само да отхвърля; разрешение дава MPFR с насочено закръгляване."],
      ["Безопасно задържане", "При липсващи метаданни, числова несигурност или непълно решение при GQA блокът се запазва. Физическото пропускане изисква съгласие от четирите глави."],
    ],
    integrationKicker: "Работеща интеграция", integrationTitle: "Действителен кеш за Transformers",
    integrationCopy: "При вече зареден поддържан модел Llama и токенизиран вход публичният адаптер компресира постоянната историческа част на KV кеша и я възстановява за стандартното ядро на вниманието. Сертифицираният изследователски път остава ясно отделен от режима само с компресия.",
    integrationLink: "Режими на интеграция",
    scienceKicker: "Съвместно проектирани представяне и доказателство", scienceTitle: "Шест компонента в един проверим път",
    science: [
      ["Блоков кодек", "Опората от първия токен и квантуваните остатъци правят историческите блокове независими."],
      ["Пряк достъп", "Байтовият индекс намира един сериализиран блок без възстановяване на предходните."],
      ["Анизотропна геометрия", "Главните направления стесняват безопасната горна граница за оценките според заявката."],
      ["Сертифицирано пропускане", "Натрупаната промяна в изхода се ограничава с 256-битова MPFR аритметика."],
      ["Обща гаранция", "Грешките от компресия и пропускане се ограничават отделно и после се съставят в обща локална граница."],
      ["Физическо условие при GQA", "Споделените данни се пропускат само при единодушно разрешение от групата глави за заявки."],
    ],
    evidenceKicker: "Актуализирани експериментални резултати", evidenceTitle: "Новите резултати са проверени и разделени по обхват.",
    evidenceCopy: "Презентацията за ученическата сесия на БАН и бележките към нея вече са авторитетен източник. Производните показатели запазват начина на изчисление и знаменателя си.",
    storageLabel: "по-малък сериализиран обем", storageScope: "91,8 → 56,2 kB · представителен локален тест",
    physicalLabel: "по-малко четене и декодиране", physicalScope: "нов експеримент при ε = 0,10 · нормализиран еквивалент 2 170/6 240",
    qualityLabel: "Top-1 съвпадение със сертификат", qualityScope: "всички 32 слоя · оценяване с действителната предходна история",
    evidenceNoteStrong: "Отчетено е и 23,14% намаление на общото време за изпълнение.", evidenceNote: "Времето, обемът, работата по блоковете и локалната грешка остават отделни показатели и не се заместват взаимно.",
    evidenceLink: "Резултати и произход на данните",
    toolsKicker: "Интерактивна лаборатория", toolsTitle: "Разгледайте механизма", toolsCopy: "Изчислете паметта, завъртете синтетична заявка спрямо анизотропната геометрия, проверете натрупаните решения и вижте защо GQA изисква единодушие.", toolsLink: "Отворете научните демонстрации",
  },
} as const;

export function HomePage({ locale }: { locale: Locale }) {
  const c = copy[locale];
  const evidence = getEvidence();
  const physical = evidence.claims.find((claim: { id: string }) => claim.id === "physical-omission-new-experiment");
  const quality = evidence.claims.find((claim: { id: string }) => claim.id === "full-model-quality");
  const storage = evidence.claims.find((claim: { id: string }) => claim.id === "storage-local-error");
  return <main lang={locale}>
    <section className="hero shell">
      <div className="hero-copy"><div className="kicker">{c.kicker}</div><h1>{c.title}</h1><p>{c.intro}</p><div className="hero-actions"><Link className="button primary" href={`${c.prefix}/docs/getting-started/`}>{c.start}</Link><Link className="button" href={`${c.prefix}/docs/mathematics/`}>{c.theorem}</Link></div><div className="install"><span>$</span><CodeBlock><code className="language-bash">pip install rack-kv{"\n"}pip install &quot;rack-kv[transformers]&quot;</code></CodeBlock><small>{c.install}</small></div></div>
      <div className="cache-diagram" role="img" aria-label={locale === "bg" ? "Точен скорошен прозорец и независимо адресируеми компресирани исторически блокове" : "Exact recent window and independently addressable compressed historical blocks"}><div className="query">{c.query}</div><div className="meta-line">{c.path}</div><div className="block-row"><span className="block omitted">B₀<small>{c.omitted}</small></span><span className="block">B₁<small>{c.decode}</small></span><span className="block omitted">B₂<small>{c.omitted}</small></span><span className="block">B₃<small>{c.decode}</small></span></div><div className="recent-row">{[0,1,2,3,4,5].map((n) => <span key={n}>{c.exact}</span>)}</div><div className="diagram-legend"><i className="legend-compressed" /> {c.historical} <i className="legend-exact" /> {c.recent}</div></div>
    </section>
    <section className="principles shell">{c.principles.map(([title, body], index) => <div key={title}><span>0{index + 1}</span><h2>{title}</h2><p>{body}</p></div>)}</section>
    <section className="quickstart-section shell"><div><div className="kicker">{c.integrationKicker}</div><h2>{c.integrationTitle}</h2><p>{c.integrationCopy}</p><Link className="text-link" href={`${c.prefix}/docs/user-guide/`}>{c.integrationLink}</Link></div><CodeBlock><code className="language-python">{quick}</code></CodeBlock></section>
    <section className="science shell"><header><div className="kicker">{c.scienceKicker}</div><h2>{c.scienceTitle}</h2></header><div className="science-grid">{c.science.map(([title, body]) => <div key={title}><span className="science-dot" /><h3>{title}</h3><p>{body}</p></div>)}</div></section>
    <section className="evidence shell"><header><div className="kicker">{c.evidenceKicker}</div><h2>{c.evidenceTitle}</h2><p>{c.evidenceCopy}</p></header><div className="metric-row"><div><strong>{storage.metrics.storage_reduction_percent}%</strong><span>{c.storageLabel}</span><small>{c.storageScope}</small></div><div><strong>{physical.metrics.block_read_decode_reduction_percent}%</strong><span>{c.physicalLabel}</span><small>{c.physicalScope}</small></div><div><strong>{quality.metrics.certified_top1_agreement_percent}%</strong><span>{c.qualityLabel}</span><small>{c.qualityScope}</small></div></div><div className="provenance-note"><strong>{c.evidenceNoteStrong}</strong><span>{c.evidenceNote}</span></div><Link className="button" href={`${c.prefix}/benchmarks/`}>{c.evidenceLink}</Link></section>
    <section className="tools shell"><div><div className="kicker">{c.toolsKicker}</div><h2>{c.toolsTitle}</h2><p>{c.toolsCopy}</p></div><Link className="button primary" href={`${c.prefix}/demo/`}>{c.toolsLink}</Link></section>
  </main>;
}

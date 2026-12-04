"use client";

import { useEffect, useRef, useState } from "react";
import hljs from "highlight.js/lib/core";
import bash from "highlight.js/lib/languages/bash";
import plaintext from "highlight.js/lib/languages/plaintext";
import python from "highlight.js/lib/languages/python";

hljs.registerLanguage("bash", bash);
hljs.registerLanguage("python", python);
hljs.registerLanguage("text", plaintext);

export function CodeBlock(props: React.HTMLAttributes<HTMLPreElement>) {
  const ref = useRef<HTMLPreElement>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const code = ref.current?.querySelector("code");
    if (code && !code.classList.contains("hljs")) hljs.highlightElement(code);
  }, [props.children]);

  async function copy() {
    await navigator.clipboard.writeText(ref.current?.innerText ?? "");
    setCopied(true);
    setTimeout(() => setCopied(false), 1200);
  }

  return <div className="code-wrap"><button onClick={copy} aria-label={copied ? "Copied" : "Copy code"}>{copied ? "Copied" : "Copy"}</button><pre ref={ref} {...props} /></div>;
}


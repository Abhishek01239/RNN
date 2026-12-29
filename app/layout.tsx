import type { Metadata, Viewport } from "next";
import Link from "next/link";
import { Header } from "@/components/header";
import { brand } from "@/lib/brand";
import { env } from "@/lib/env";
import { getViewer } from "@/lib/supabase/server";
import "./globals.css";

export const metadata: Metadata = { metadataBase: new URL(env.appUrl), title: { default: `${brand.name}: ${brand.tagline}`, template: `%s | ${brand.name}` },
  description: "Free automation templates that you configure without code and run on your own infrastructure." };
export const viewport: Viewport = { themeColor: [{ media: "(prefers-color-scheme: light)", color: "#ffffff" }, { media: "(prefers-color-scheme: dark)", color: "#151922" }] };
export const dynamic = "force-dynamic";

const theme = `try{var t=localStorage.getItem("theme");if(t==="dark"||(!t&&matchMedia("(prefers-color-scheme: dark)").matches))document.documentElement.classList.add("dark")}catch(e){}`;
const footer: [string, [string, string][]][] = [
  ["Product", [["/explore", "Explore automations"], ["/categories", "Categories"], ["/deployment", "Deployment"], ["/pricing", "Pricing"]]],
  ["Learn", [["/docs/getting-started", "Getting started"], ["/docs/troubleshooting", "Troubleshooting"], ["/docs/custom-templates", "Create a template"]]],
  ["Trust", [["/docs/security", "Security and privacy"], ["/docs/privacy", "Privacy policy"], ["/docs/terms", "Terms of use"], ["/integrations", "Integrations"], ["/community", "Community"]]],
];

export default async function Layout({ children }: { children: React.ReactNode }) {
  const user = await getViewer();
  return (
    <html lang="en" suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: theme }} /></head>
      <body className="flex min-h-dvh flex-col">
        <Header user={user && { name: user.name, isAdmin: user.isAdmin }} />
        <main id="main" className="flex-1">{children}</main>
        <footer className="mt-20 border-t border-rule bg-sunk">
          <div className="wrap grid gap-8 py-10 sm:grid-cols-[2fr_1fr_1fr_1fr]">
            <div><p className="text-lg font-extrabold">{brand.name}</p><p className="mt-1 max-w-xs text-soft">{brand.tagline}.</p></div>
            {footer.map(([title, items]) => <nav key={title} aria-label={title}><p className="font-bold">{title}</p><ul className="mt-2">{items.map(([href, label]) => <li key={href}><Link href={href} className="inline-block py-1.5 text-soft hover:text-ink hover:underline">{label}</Link></li>)}</ul></nav>)}
          </div>
        </footer>
      </body>
    </html>
  );
}

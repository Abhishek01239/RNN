"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Menu, Moon, Sun, X } from "lucide-react";
import { useState } from "react";
import { brand } from "@/lib/brand";
import { send } from "@/lib/client";
import { hasServer } from "@/lib/edition";

const all = [["/explore", "Explore Automations"], ["/categories", "Categories"], ["/dashboard", "My Automations"], ["/deployment", "Deployment"], ["/docs", "Documentation"], ["/community", "Community"], ["/pricing", "Pricing"]] as const;
const links = all.filter(([href]) => hasServer || !["/dashboard", "/community"].includes(href));

export function Logo() {
  return (
    <Link href="/" aria-label={`${brand.name} home`} className="flex items-center gap-2.5 text-xl font-extrabold tracking-tight">
      <svg aria-hidden viewBox="0 0 32 32" className="size-8"><rect width="32" height="32" rx="6" fill="var(--sheet)" /><path d="M7 21h7l4-10h7" fill="none" stroke="#1a1d26" strokeWidth="3" /><circle cx="7" cy="21" r="3.5" fill="#fff" stroke="#1a1d26" strokeWidth="2.5" /><circle cx="25" cy="11" r="3.5" fill="#fff" stroke="#1a1d26" strokeWidth="2.5" /></svg>
      {brand.name}
    </Link>
  );
}

function Theme() {
  const flip = () => { const dark = document.documentElement.classList.toggle("dark"); try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch { /* storage can be off */ } };
  return <button type="button" onClick={flip} aria-label="Switch between light and dark" className="grid size-11 place-items-center rounded-md hover:bg-sunk"><Moon aria-hidden className="size-5 dark:hidden" /><Sun aria-hidden className="hidden size-5 dark:block" /></button>;
}

export function Header({ user }: { user: { name: string; isAdmin: boolean } | null }) {
  const [openAt, setOpenAt] = useState<string | null>(null);
  const path = usePathname(), open = openAt === path; // moving to another page closes the menu
  const logout = async () => { await send("POST", "/api/auth", { action: "logout" }); location.href = "/"; };
  const account = user ? (
    <>
      <Link href="/integrations" className="block rounded-md px-3 py-2.5 font-medium hover:bg-sunk">Integrations</Link>
      {user.isAdmin && <Link href="/admin" className="block rounded-md px-3 py-2.5 font-medium hover:bg-sunk">Admin</Link>}
      <Link href="/account" className="block rounded-md px-3 py-2.5 font-medium hover:bg-sunk">Account</Link>
      <button type="button" onClick={logout} className="block w-full rounded-md px-3 py-2.5 text-left font-medium hover:bg-sunk">Log out</button>
    </>
  ) : null;
  return (
    <header className="sticky top-0 z-20 border-b border-rule bg-page">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:m-2 focus:bg-panel focus:p-3">Skip to content</a>
      <div className="wrap flex h-16 max-w-7xl items-center gap-4">
        <Logo />
        <nav aria-label="Main" className="ml-3 hidden gap-0.5 xl:flex">
          {links.map(([href, label]) => <Link key={href} href={href} aria-current={path.startsWith(href) ? "page" : undefined} className="rounded-md px-2.5 py-2 text-[0.95rem] font-medium hover:bg-sunk aria-[current]:underline aria-[current]:decoration-sheet aria-[current]:decoration-4 aria-[current]:underline-offset-[0.45rem]">{label}</Link>)}
        </nav>
        <div className="ml-auto flex items-center gap-1">
          {hasServer && <Theme />}
          {!hasServer ? null : user ? (
            <details key={path} className="relative hidden xl:block">
              <summary className="flex h-11 max-w-40 list-none items-center truncate rounded-md px-3 font-semibold hover:bg-sunk">{user.name}</summary>
              <div className="panel absolute right-0 mt-1 w-48 p-1.5 shadow-lg">{account}</div>
            </details>
          ) : <div className="hidden gap-2 sm:flex"><Link href="/login" className="btn border-transparent">Log in</Link><Link href="/signup" className="btn btn-main">Sign up</Link></div>}
          <button type="button" aria-expanded={open} aria-controls="menu" aria-label={open ? "Close menu" : "Open menu"} onClick={() => setOpenAt(open ? null : path)} className="grid size-11 place-items-center rounded-md hover:bg-sunk xl:hidden">{open ? <X aria-hidden /> : <Menu aria-hidden />}</button>
        </div>
      </div>
      {open && (
        <nav id="menu" aria-label="Menu" className="wrap max-h-[calc(100dvh-4rem)] overflow-y-auto border-t border-rule py-3 xl:hidden">
          {links.map(([href, label]) => <Link key={href} href={href} className="block rounded-md px-3 py-2.5 font-medium hover:bg-sunk">{label}</Link>)}
          {hasServer && <div className="mt-2 border-t border-rule pt-2">{account ?? <div className="grid grid-cols-2 gap-2 p-1"><Link href="/login" className="btn">Log in</Link><Link href="/signup" className="btn btn-main">Sign up</Link></div>}</div>}
        </nav>
      )}
    </header>
  );
}

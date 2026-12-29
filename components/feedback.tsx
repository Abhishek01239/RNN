"use client";
import { useRouter } from "next/navigation";
import { Heart, Star } from "lucide-react";
import { useState } from "react";
import { messageOf, send } from "@/lib/client";

export function Feedback(p: { id: string; signedIn: boolean; favorite: boolean; rating: number | null; canRate: boolean; average: number | null; count: number }) {
  const router = useRouter();
  const [favorite, setFavorite] = useState(p.favorite), [rating, setRating] = useState(p.rating), [error, setError] = useState("");
  const act = async (work: () => Promise<unknown>) => { setError(""); try { await work(); router.refresh(); } catch (e) { setError(messageOf(e)); } };
  const save = () => p.signedIn ? act(async () => { await send(favorite ? "DELETE" : "PUT", `/api/templates/${p.id}/favorite`); setFavorite(!favorite); }) : router.push(`/login?next=/automations/${p.id}`);
  return (
    <div className="mt-5">
      <button type="button" className="btn w-full" aria-pressed={favorite} onClick={save}><Heart aria-hidden className={`size-5 ${favorite ? "fill-current text-bad" : ""}`} />{favorite ? "Saved" : "Save for later"}</button>
      <p className="mt-4 font-semibold">{p.average === null ? "No ratings yet" : `Rated ${p.average} of 5 by ${p.count}`}</p>
      {p.canRate ? <div role="group" aria-label="Your rating" className="flex">{[1, 2, 3, 4, 5].map((n) => <button type="button" key={n} aria-label={`${n} of 5`} aria-pressed={rating === n} onClick={() => act(async () => { await send("PUT", `/api/templates/${p.id}/rating`, { rating: n }); setRating(n); })} className="grid size-11 place-items-center"><Star aria-hidden className={`size-6 ${rating && n <= rating ? "fill-sheet text-warn" : "text-control"}`} /></button>)}</div>
        : <p className="text-sm text-soft">You can rate it after your own copy has run.</p>}
      {error && <p role="alert" className="mt-2 text-bad">{error}</p>}
    </div>
  );
}

"use client";
export default function ErrorPage({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  return <div className="wrap py-24 text-center"><h1>This page could not load</h1><p className="mt-3 text-soft">Try again in a moment.{error.digest && ` If it keeps failing, report code ${error.digest}.`}</p><button type="button" onClick={reset} className="btn btn-main mt-6">Try again</button></div>;
}

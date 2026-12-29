import Link from "next/link";
export default function NotFound() {
  return <div className="wrap py-24 text-center"><h1>This page does not exist</h1><p className="mt-3 text-soft">The link may be old, or the automation was unpublished.</p><Link href="/explore" className="btn btn-main mt-6">Explore automations</Link></div>;
}

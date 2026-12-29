import { Activity, Bell, Briefcase, Calendar, ChartColumn, Check, Clock, Code, Copy, Database, Download, FileText, Filter, Folder, Globe, Image as Picture, Link2, List, Mail, Megaphone, MessageSquare, MousePointer, Paperclip, PenLine, Repeat, Rss, Scissors, Search, Send, Share2, ShoppingCart, Sparkles, Table, Tags, Trash2, Upload, User, Video, Webhook, TextCursorInput, type LucideIcon } from "lucide-react";

const icons: Record<string, LucideIcon> = {
  activity: Activity, bell: Bell, briefcase: Briefcase, calendar: Calendar, chart: ChartColumn, check: Check, clock: Clock, code: Code, copy: Copy, database: Database,
  download: Download, file: FileText, filter: Filter, folder: Folder, form: TextCursorInput, globe: Globe, image: Picture, link: Link2, list: List, mail: Mail, megaphone: Megaphone, message: MessageSquare,
  mouse: MousePointer, paperclip: Paperclip, pen: PenLine, repeat: Repeat, rss: Rss, scissors: Scissors, search: Search, send: Send, share: Share2, cart: ShoppingCart, sparkles: Sparkles,
  table: Table, tags: Tags, trash: Trash2, upload: Upload, user: User, youtube: Video, webhook: Webhook,
};
export function Icon({ name, className = "size-5" }: { name: string; className?: string }) {
  const Shape = icons[name] ?? Folder;
  return <Shape aria-hidden className={className} strokeWidth={1.75} />;
}

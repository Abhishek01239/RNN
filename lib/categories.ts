export interface Category { id: string; name: string; icon: string; description: string; parent_id: string | null }
const c = (id: string, name: string, icon: string, description: string): Category => ({ id, name, icon, description, parent_id: null });

/** Starting categories, used until a database is connected. A test keeps them equal to the migration. */
export const seedCategories: Category[] = [
  c("data-entry", "Data Entry & Management", "table", "Move and clean records without copy and paste."),
  c("social-media", "Social Media Automation", "share", "Plan, publish and measure posts."),
  c("youtube", "YouTube Automation", "youtube", "Upload and schedule videos."),
  c("email", "Email Automation", "mail", "Sort, log and send email."),
  c("web-automation", "Web Automation", "mouse", "Repeat steps on websites."),
  c("web-scraping", "Web Scraping", "globe", "Collect public data from websites."),
  c("ai", "AI Automation", "sparkles", "Summarize, label and understand text."),
  c("business", "Business Automation", "briefcase", "Keep daily operations moving."),
  c("marketing", "Marketing Automation", "megaphone", "Reach people at the right time."),
  c("ecommerce", "E-commerce Automation", "cart", "Orders, stock and prices."),
  c("finance", "Finance & Reporting", "chart", "Numbers, on time."),
  c("developer", "Developer Automation", "code", "Less routine work around code."),
  c("devops", "DevOps Automation", "activity", "Watch and maintain your services."),
  c("file-management", "File Management", "file", "Convert, rename and organize files."),
  c("database", "Database Automation", "database", "Copy, back up and sync data."),
  c("productivity", "Productivity Automation", "check", "Small routines that save time."),
  c("content-creation", "Content Creation", "pen", "Drafts and images from your ideas."),
  c("customer-support", "Customer Support", "message", "Answer faster and miss nothing."),
  c("research", "Research Automation", "search", "Follow a topic and its sources."),
  c("personal", "Personal Automation", "user", "Reminders and routines for you."),
];

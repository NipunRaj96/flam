# flam: a Telegram bot that applies to jobs for you

**flam** applies to jobs from Telegram. Send it anything that says how to apply. It writes the answers in your own words, shows you a preview, and submits only after you send `/approve`.

## What you can send it

- A **form or career-page link**: Google Forms, MS Forms, Typeform, Notion Forms, or any career page (Ashby, Lever, Keka, Greenhouse-style). Job-description links on Ashby, Lever and Keka go straight to their application form, and on other sites flam follows the page's own Apply link.
- A post that says **"mail me at …"**: paste it, forward it, or send a **screenshot**. flam reads the image, finds the address and follows the post's instructions, such as the exact subject line.
- A **job PDF**.

For forms it fills the fields and shows a numbered preview. For email it writes the subject and body and gives you a one-tap **Open in Gmail** link. It doesn't send mail by itself (see Limits).

## How answers are written

- Plain, specific and in the first person. No buzzwords, no "I am excited to…", no markdown, no em dashes. A jargon check rewrites any answer that slips.
- **Only facts from your profile.** Plain questions (name, college, phone, notice period) come from your saved facts. Anything flam doesn't know is flagged for you, never guessed. Visa status, gender and similar personal questions are never answered for you.
- **Your own answers first.** With `/answers` you keep an answer bank: your words for common questions (why you're leaving, agents you've built, your hardest problem…). flam builds matching answers from it, and it reuses any answer you rewrote with `/edit` and submitted.
- It reads the job description page before writing "why us" answers. With no description it says nothing about the company instead of guessing.
- It respects limits like "max 300 characters" or "in 100 words".

## Quick start

```bash
git clone https://github.com/NipunRaj96/flam.git && cd flam
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp secrets/.env.example secrets/.env      # then fill it in
python -m bot.main
```

`secrets/.env`:

```env
TELEGRAM_BOT_TOKEN=...            # from @BotFather
GROQ_API_KEY=...
GEMINI_API_KEY=...                # optional, see "Models"
ALLOWED_TELEGRAM_IDS=123456789    # your numeric Telegram user id; flam won't start without it
MAX_DAILY_SUBMISSIONS=20
# NUDGE_HOUR=9                    # daily "jobs waiting" message, in NUDGE_TZ (default Asia/Kolkata)
# FLAM_IDLE_MINUTES=30            # close a form left open this long without /approve
```

### Models

flam routes each AI call by what it contains:

- **Job posts, screenshots and public GitHub READMEs** go to Gemini first (`gemini-4-hydrogen`, then `gemini-3.8-flash`, then `gemini-3.5-flash-lite`), with Groq as backup.
- **Anything with your resume or answers** stays on Groq (`qwen/qwen3.8-27b`), because Google may use free-tier prompts to improve its products. Gemini is used for these only when Groq is rate-limited or out of daily quota.

Short waits are retried and long ones switch models. When everything is out for the day, flam says so instead of guessing.

### Hosting

`space/deploy.sh` uploads flam to a Hugging Face Space. Only files git tracks are uploaded, so secrets and data never are. The Space runs the bot next to a small Gradio status page, which UptimeRobot pings every 5 minutes so the Space doesn't sleep. Everything that must survive a restart (the database, your resume PDF and the job queue) lives in a private storage bucket mounted at `/data`.

## Commands

| Command | What it does |
|---|---|
| `/upload` | Save your resume (PDF or text). The PDF is kept for file-upload fields |
| `/update_github <user>` | Pull and summarise your public repos |
| `/linkedin` | Add your LinkedIn profile (pasted text or its "Save to PDF") |
| `/fact <key> <value>` | Facts a resume doesn't say. Several at once: `/fact notice_period 30 days, expected_ctc 12 LPA` |
| `/answers` | Your answer bank as a file; send it back edited. `/answers <key> <text>` changes one answer |
| `/template` | How your answers should sound |
| `/jobs` · `/stop` | Work through the queued jobs one preview at a time · stop without skipping the one on screen |
| `/edit <n> <answer>` | Change answer *n* in the preview (`/edit subject …` / `/edit body …` for email) |
| `/approve` · `/cancel` | Submit, or discard, the pending application |
| `/profile` · `/history` · `/logs` | What flam knows about you · past applications · recent logs |

## Job queue (career-ops)

A nightly [career-ops](https://github.com/career-ops-hq/career-ops) search appends ranked jobs to `flam-queue.tsv`. At 9:00 India time flam tells you how many are waiting. `/jobs` opens them one at a time, and each `/approve` or `/cancel` moves on to the next. YC roles show a ready-to-paste founder note, since Work at a Startup needs your login. Confirmed submissions are logged to the career-ops tracker.

## Safety

- **Nothing is sent without `/approve`.** Your answers and resume file go into the page only after you approve, so a page's scripts can't read them while you're still looking at the preview.
- **Old commands don't count.** An `/approve`, `/edit` or `/cancel` sent before the current preview appeared (a double tap, or one typed while the next job was loading) is ignored. Editing an old message doesn't run it again.
- **Only you.** flam answers only the Telegram ids in `ALLOWED_TELEGRAM_IDS`, only in private chats, and refuses to start without one.
- **Public internet only.** Every browser request, redirect hop, pop-up and WebSocket is checked, and all traffic goes through a local proxy. The proxy looks up each host once, refuses private and cloud-metadata addresses, and connects to exactly the address it checked, so a link can't reach internal services (including through DNS rebinding).
- **No duplicates.** A finished application to the same job is blocked. Failed or cancelled attempts can be retried.
- **Submits are verified.** If flam can't confirm a submit went through, it tells you and keeps it as applied so you don't apply twice.
- **Consent boxes are never ticked for you.** Forms left open for 30 minutes are closed.

## Layout

```
bot/            Telegram handlers, pending state, job queue, entry point
intake/         post.py: reads a post once (role, company, contact, what they ask for)
classifier/     link.py: form link vs email vs career page; job page <-> form page
generator/      answer_generator.py (facts first, model second), answer_bank.py, prompts.py, humanize.py, llm.py
executor/       form_executor.py (known platforms, form_knowledge_base/*.json), confirm.py
custom_page/    executor.py: DOM scan of any career page, fill and resume upload on /approve
email_service/  router.py: draft, Gmail/mailto links, receipt
context/        resume (two-column aware), GitHub and LinkedIn store, facts
net_guard.py    public-internet checks for the browser and httpx
egress_proxy.py local proxy that pins each host to the address it checked
idempotency.py  duplicate guard, rate limit, application lifecycle
space/          Hugging Face Space app and deploy script
```

## Tests

Nothing below needs Telegram or an AI key. All but the first need `playwright install chromium`.

```bash
python -m tests.test_offline      # parsing, routing, prompts, queue, facts
python -m tests.test_user_flows   # a fake Telegram chat against local test pages
python -m tests.test_stop         # /jobs and /stop
python -m tests.test_answers      # answer bank and learning from your edits
python -m tests.test_security     # stale commands, DNS rebinding, nothing before /approve, uploads
```

`tests/eval_prompts.py` checks answer quality on a real resume, and does use the AI keys.

## Limits

- **Email isn't sent automatically.** You tap the Gmail link, attach your resume and press send; `/approve` then logs it.
- Google Forms is the most tested platform. MS Forms, Typeform and Notion selectors haven't been checked against live forms.
- Career pages: single-page forms only. Multi-step portals (Workday-style), CAPTCHAs and custom dropdown widgets are flagged, not handled. Forms behind a login can't be opened.
- File uploads other than your resume aren't supported.
- `/edit` can't change answers on Typeform, because the live step has already moved on.

## License

MIT

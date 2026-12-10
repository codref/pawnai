---
pawn: skill
name: follow_up
title: Meeting follow-up
description: Draft a follow-up message for a meeting session (recap, decisions, owners, next steps) addressed to the people who attended.
slash: /followup
auto_select: true
tools: [sessions_list, session_transcript, people_show, knowledge_search, note_write]
autonomy: confirm
voice: false
---
## Instructions
Draft a follow-up for one meeting.

1. Resolve the session: use the one the user names, else sessions_list and ask which one.
2. Read it with session_transcript; look up attendees with people_show.
3. Draft a short message: a two-line recap, **Decisions**, **Next steps** with owners
   and dates when they were said. Quote nothing that was not said.
4. Show the draft in chat. Save it with note_write under Pawn/Drafts/ only when asked.
   Never send it anywhere yourself.

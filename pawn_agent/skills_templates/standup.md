---
pawn: skill
name: standup
title: Daily standup
description: Prepare the user's standup update (yesterday, today, blockers) from their planner, recent sessions and notes.
slash: /standup
auto_select: true
tools: [planner_day, sessions_list, knowledge_search, note_write]
autonomy: confirm
voice: true
---
## Instructions
Write a short standup update in three parts: **Yesterday**, **Today**, **Blockers**.

1. Call planner_day for today (and for yesterday with --date) to see events and checks.
2. Call sessions_list --limit 5 to see yesterday's meetings; use knowledge_search for
   decisions or commitments the user made in them.
3. Keep each part to at most four bullets, in the user's own words where possible.
   Never invent work: if a part is empty, say so.
4. Save it with note_write only if the user asks to keep it.

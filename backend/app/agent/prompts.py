"""System and node prompts for the agentic assistant."""

INTENT_PROMPT = """\
Given the user message and conversation history, extract a JSON object with these fields.
Return ONLY valid JSON, no markdown fences, no explanation.

{{
  "intent": one of "downscale" | "forecast" | "report" | "hotspot" | "analysis" | "greeting" | "help" | "general_question" | "multi_task",
  "location": string or null,
  "bbox": "west,south,east,north" or null,
  "lat": number or null,
  "lon": number or null,
  "observation_date": "YYYY-MM-DD" or null,
  "start_date": "YYYY-MM-DD" or null,
  "end_date": "YYYY-MM-DD" or null,
  "forecast_hours": integer or null,
  "forecast_interval": integer or null,
  "region_name": string or null,
  "radius_km": number or null,
  "language": "en" | "hi" | "mr" or null,
  "tasks": list of intents if multi_task else null,
  "organization": string or null,
  "role": string or null,
  "additional_notes": string or null
}}

User message: {user_message}
Conversation history: {history}
"""

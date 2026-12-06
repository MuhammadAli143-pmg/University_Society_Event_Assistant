import os
import csv
from pathlib import Path
from typing import Type

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
from crewai.tools import BaseTool

load_dotenv()

APP_DIR = Path(__file__).parent
EVENT_FILE = APP_DIR / "event_info.txt"
ATTENDEES_FILE = APP_DIR / "attendees.csv"
MODEL_ID = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_STEPS = 6
CAPACITY = 100

# ---------- CrewAI custom tools ----------

class FAQQuery(BaseModel):
    query: str = Field(..., description="Question about the event.")

class NoArgs(BaseModel):
    pass

class RegistrationInput(BaseModel):
    name: str = Field(..., description="Attendee full name.")
    email: str = Field(..., description="Attendee email.")
    department: str = Field(..., description="Attendee department.")

class ReminderInput(BaseModel):
    audience: str = Field(..., description="Intended reminder audience.")
    purpose: str = Field(..., description="What the reminder should communicate.")

class SearchEventFAQ(BaseTool):
    name: str = "search_event_faq"
    description: str = "Search the event information file for details relevant to a question."
    args_schema: Type[BaseModel] = FAQQuery

    def _run(self, query: str) -> str:
        if not EVENT_FILE.exists():
            return "Event information file is missing."
        content = EVENT_FILE.read_text(encoding="utf-8")
        terms = [word.lower().strip(".,?!:") for word in query.split() if len(word) > 2]
        matches = [line for line in content.splitlines()
                   if any(term in line.lower() for term in terms)]
        return "\n".join(matches[:12]) if matches else content

class CheckSeatAvailability(BaseTool):
    name: str = "check_seat_availability"
    description: str = "Check how many event seats remain. Capacity is 100."
    args_schema: Type[BaseModel] = NoArgs

    def _run(self) -> str:
        if not ATTENDEES_FILE.exists():
            return "Attendee CSV is missing."
        with ATTENDEES_FILE.open(newline="", encoding="utf-8") as file:
            count = sum(1 for _ in csv.DictReader(file))
        return f"Registered: {count}; capacity: {CAPACITY}; remaining: {max(0, CAPACITY-count)}."

class RegisterAttendee(BaseTool):
    name: str = "register_attendee"
    description: str = "Register an attendee by adding a row to attendees.csv. The app asks the human for approval before calling this tool."
    args_schema: Type[BaseModel] = RegistrationInput

    def _run(self, name: str, email: str, department: str) -> str:
        if not ATTENDEES_FILE.exists():
            with ATTENDEES_FILE.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["name", "email", "department"])
                writer.writeheader()
        with ATTENDEES_FILE.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if any(row["email"].strip().lower() == email.strip().lower() for row in rows):
            return f"Registration not added: {email} is already registered."
        if len(rows) >= CAPACITY:
            return "Registration not added: the event is full."
        with ATTENDEES_FILE.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["name", "email", "department"])
            writer.writerow({"name": name, "email": email, "department": department})
        return f"Registration successful for {name} ({email})."

class DraftReminder(BaseTool):
    name: str = "draft_reminder"
    description: str = "Create a reminder draft. It does not send or save a message."
    args_schema: Type[BaseModel] = ReminderInput

    def _run(self, audience: str, purpose: str) -> str:
        event_info = EVENT_FILE.read_text(encoding="utf-8")
        return (f"Reminder for {audience}\n\n"
                f"This is a reminder about the AI & Innovation Society Annual Tech Meetup. "
                f"Purpose: {purpose}.\n\n{event_info}\n\n"
                "Please arrive a little early. We look forward to seeing you!")

TOOLS = [
    SearchEventFAQ(),
    CheckSeatAvailability(),
    RegisterAttendee(),
    DraftReminder(),
]
TOOL_MAP = {tool.name: tool for tool in TOOLS}

def tool_schema(tool):
    schema = tool.args_schema.model_json_schema()
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": {
                "type": "object",
                "properties": schema.get("properties", {}),
                "required": schema.get("required", []),
                "additionalProperties": False,
            },
        },
    }

GROQ_TOOLS = [tool_schema(tool) for tool in TOOLS]
SYSTEM_PROMPT = """
You are a University Society Event Assistant.
Use the provided tools for event facts, seat counts, attendee registrations, and reminder drafts.
Never invent event details. Ask for missing registration fields before attempting registration.
For registration, collect full name, email, and department.
A registration changes the CSV and the application will request human approval first.
Never claim that an action succeeded unless the tool result confirms it.
A reminder is only a draft; never claim that it was sent.
Be concise and helpful.
"""

def run_agent(user_request: str, api_key: str, approve_registration: bool):
    client = Groq(api_key=api_key)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_request},
    ]
    logs = []

    for step in range(1, MAX_STEPS + 1):
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            tools=GROQ_TOOLS,
            tool_choice="auto",
            temperature=0.2,
        )
        assistant_message = response.choices[0].message
        messages.append(assistant_message.model_dump(exclude_none=True))

        if not assistant_message.tool_calls:
            return assistant_message.content or "The assistant returned an empty response.", logs

        for call in assistant_message.tool_calls:
            name = call.function.name
            try:
                import json
                args = json.loads(call.function.arguments or "{}")
            except Exception:
                args = {}
            logs.append({"step": step, "stage": "THINK / ACT", "tool": name, "arguments": args})

            if name not in TOOL_MAP:
                result = f"Unknown tool: {name}"
            elif name == "register_attendee" and not approve_registration:
                result = "Human approval was not granted. No registration was made. Ask the user to approve and try again."
            else:
                try:
                    result = TOOL_MAP[name].run(**args)
                except Exception as exc:
                    result = f"Tool error: {exc}"

            logs.append({"step": step, "stage": "OBSERVE", "tool": name, "result": str(result)})
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(result),
            })

    return f"Stopped safely after reaching the {MAX_STEPS}-step limit.", logs

# ---------- Streamlit UI ----------

st.set_page_config(page_title="University Event Assistant", page_icon="🎓", layout="centered")
st.title("🎓 University Society Event Assistant")
st.caption("CrewAI custom tools · Groq LLM · Human approval for registrations")

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("GROQ_API_KEY", None)
    except Exception:
        api_key = None

if not api_key:
    st.warning("Add GROQ_API_KEY to your .env file or Streamlit Secrets.")
    api_key = st.text_input("Groq API key", type="password")

st.info("Ask about event details, remaining seats, attendee registration, or a reminder draft.")
request = st.text_area(
    "What would you like the assistant to do?",
    placeholder="Example: Where and when is the meetup?",
    height=110,
)
approve = st.checkbox(
    "I approve a registration if the assistant requests one. (Only applies to this run.)",
    value=False,
)

if st.button("Run assistant", type="primary", disabled=not (api_key and request.strip())):
    with st.spinner("Assistant is working..."):
        try:
            answer, logs = run_agent(request.strip(), api_key, approve)
            st.subheader("Assistant response")
            st.write(answer)
            with st.expander("Execution log (Think → Act → Observe)", expanded=True):
                for item in logs:
                    st.markdown(f"**Step {item['step']} — {item['stage']} — {item['tool']}**")
                    st.json(item.get("arguments", item.get("result")))
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")

st.divider()
st.subheader("Current registrations")
if ATTENDEES_FILE.exists():
    with ATTENDEES_FILE.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    st.metric("Registered attendees", len(rows))
    st.dataframe(rows, use_container_width=True)
else:
    st.caption("No registration file found yet.")

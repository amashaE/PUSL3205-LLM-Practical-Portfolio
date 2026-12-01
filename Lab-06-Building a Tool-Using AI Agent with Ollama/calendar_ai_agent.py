
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)
from langchain_ollama import ChatOllama

# Import the two Google Calendar tools
from calendar_agent import (
    check_todays_schedule,
    create_calendar_event
)


# --------------------------------------------------
# 1. INITIALISE THE AI MODEL AND TOOLS
# --------------------------------------------------

model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

tools = [
    check_todays_schedule,
    create_calendar_event
]

tools_by_name = {
    selected_tool.name: selected_tool
    for selected_tool in tools
}

model_with_tools = model.bind_tools(tools)


# --------------------------------------------------
# 2. AGENT INSTRUCTIONS
# --------------------------------------------------

today = datetime.now(
    ZoneInfo("Asia/Colombo")
).strftime("%Y-%m-%d")

SYSTEM_PROMPT = f"""
You are a Google Calendar AI assistant.

Today's date is {today}.
The user's timezone is Asia/Colombo (Sri Lanka).

You have access to two tools:

1. Check Today's Schedule:
   Use check_todays_schedule when the user asks about
   today's events, meetings, or schedule.

2. Create Calendar Event:
   Use create_calendar_event when the user explicitly
   asks you to create or add an event.

IMPORTANT RULES:

- Always use the schedule tool to check today's events.
- Never invent calendar events or claim an event exists
  without checking the calendar.
- Before creating an event, make sure you know its title,
  date, start time, and end time.
- If any required information is missing, ask the user.
- Do not create events unless the user explicitly requests it.
- Use YYYY-MM-DD HH:MM for event date and time arguments.
- Interpret all event times using Asia/Colombo.
- Never claim an event was created unless the tool confirms it.
- Report tool errors honestly.
- Give clear and helpful answers.
"""


# --------------------------------------------------
# 3. AGENT CONVERSATION LOOP
# --------------------------------------------------

def run_agent():

    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]

    print("\nGoogle Calendar AI Agent")
    print("Tools: Check Today's Schedule | Create Event")
    print("Type 'exit' to stop.\n")

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Agent: Goodbye!")
            break

        if not user_input:
            continue

        messages.append(
            HumanMessage(content=user_input)
        )

        try:

            for _ in range(6):

                response = model_with_tools.invoke(messages)

                messages.append(response)

                if not response.tool_calls:
                    break

                for tool_call in response.tool_calls:

                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    tool_id = tool_call["id"]

                    print(f"\n[Using tool: {tool_name}]")

                    selected_tool = tools_by_name[tool_name]

                    tool_result = selected_tool.invoke(tool_args)

                    print(f"[Tool result: {tool_result}]")

                    messages.append(
                        ToolMessage(
                            content=str(tool_result),
                            tool_call_id=tool_id
                        )
                    )

            else:
                raise RuntimeError(
                    "Maximum tool-call limit reached."
                )

            answer = response.content

            print(f"\nAgent: {answer}\n")

        except Exception as error:

            print(f"\nAgent error: {error}\n")


# --------------------------------------------------
# 4. RUN THE AGENT
# --------------------------------------------------

if __name__ == "__main__":
    run_agent()

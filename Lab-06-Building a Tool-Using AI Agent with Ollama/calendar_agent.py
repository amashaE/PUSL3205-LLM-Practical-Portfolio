
import os
from pathlib import Path
from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_core.tools import tool


# Project folder and Google Calendar settings
BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"

SCOPES = ["https://www.googleapis.com/auth/calendar"]
TIMEZONE = ZoneInfo("Asia/Colombo")


def get_calendar_service():
    """Authenticate the user and connect to Google Calendar."""

    credentials = None

    # Reuse previously saved authentication
    if TOKEN_FILE.exists():
        credentials = Credentials.from_authorized_user_file(
            str(TOKEN_FILE), SCOPES
        )

    # Refresh or request authorization if necessary
    if credentials and credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())

    if not credentials or not credentials.valid:
        if not CREDENTIALS_FILE.exists():
            raise FileNotFoundError(
                "credentials.json was not found in the project folder."
            )

        flow = InstalledAppFlow.from_client_secrets_file(
            str(CREDENTIALS_FILE), SCOPES
        )

        credentials = flow.run_local_server(port=0)

    # Save the authentication token for future use
    TOKEN_FILE.write_text(credentials.to_json(), encoding="utf-8")

    return build("calendar", "v3", credentials=credentials)


@tool
def check_todays_schedule() -> str:
    """Check and display today's Google Calendar events."""

    try:
        service = get_calendar_service()

        now = datetime.now(TIMEZONE)
        start_of_day = datetime.combine(
            now.date(), time.min, tzinfo=TIMEZONE
        )
        end_of_day = start_of_day + timedelta(days=1)

        events_result = service.events().list(
            calendarId="primary",
            timeMin=start_of_day.isoformat(),
            timeMax=end_of_day.isoformat(),
            singleEvents=True,
            orderBy="startTime"
        ).execute()

        events = events_result.get("items", [])

        if not events:
            return "You have no events scheduled for today."

        result = ["Today's Google Calendar schedule:"]

        for event in events:
            start = event["start"].get(
                "dateTime", event["start"].get("date")
            )
            end = event["end"].get(
                "dateTime", event["end"].get("date")
            )

            if "T" in start:
                start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
                end_dt = datetime.fromisoformat(end.replace("Z", "+00:00"))

                start_time = start_dt.astimezone(TIMEZONE).strftime("%I:%M %p")
                end_time = end_dt.astimezone(TIMEZONE).strftime("%I:%M %p")
                time_text = f"{start_time} - {end_time}"
            else:
                time_text = "All day"

            result.append(
                f"- {time_text}: {event.get('summary', 'Untitled event')}"
            )

        return "\n".join(result)

    except Exception as error:
        return f"Could not retrieve today's schedule: {error}"


@tool
def create_calendar_event(
    title: str,
    start_datetime: str,
    end_datetime: str,
    description: str = ""
) -> str:
    """
    Create a Google Calendar event.

    Datetime format: YYYY-MM-DD HH:MM
    Example: 2026-12-02 14:00
    Times are interpreted in Asia/Colombo.
    """

    try:
        start = datetime.strptime(
            start_datetime, "%Y-%m-%d %H:%M"
        ).replace(tzinfo=TIMEZONE)

        end = datetime.strptime(
            end_datetime, "%Y-%m-%d %H:%M"
        ).replace(tzinfo=TIMEZONE)

        if end <= start:
            return "Error: The end time must be later than the start time."

        if start <= datetime.now(TIMEZONE):
            return "Error: Please choose a future start time."

        service = get_calendar_service()

        event = {
            "summary": title,
            "description": description,
            "start": {
                "dateTime": start.isoformat(),
                "timeZone": "Asia/Colombo"
            },
            "end": {
                "dateTime": end.isoformat(),
                "timeZone": "Asia/Colombo"
            }
        }

        created_event = service.events().insert(
            calendarId="primary",
            body=event
        ).execute()

        return (
            f"Event created successfully!\n"
            f"Title: {created_event.get('summary')}\n"
            f"Start: {start.strftime('%Y-%m-%d %I:%M %p')}\n"
            f"End: {end.strftime('%Y-%m-%d %I:%M %p')}\n"
            f"Event link: {created_event.get('htmlLink')}"
        )

    except ValueError:
        return "Invalid date/time format. Use YYYY-MM-DD HH:MM."

    except Exception as error:
        return f"Could not create calendar event: {error}"


if __name__ == "__main__":
    print("Google Calendar tools are ready.")
    print("Available tools:")
    print("- check_todays_schedule")
    print("- create_calendar_event")

    print("\nTesting today's schedule...")
    print(check_todays_schedule.invoke({}))

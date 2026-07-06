import asyncio
import pandas as pd
import json
from google.adk.agents.llm_agent import Agent
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.runners import Runner
from google.adk.events.event import Event

# Mock tools
def run_dataset_profiler(dataset_path: str) -> str:
    """Profiles a dataset and returns metadata as a JSON string."""
    try:
        df = pd.read_csv(dataset_path)
        shape = df.shape
        return json.dumps({"shape": shape, "status": "success"})
    except Exception as e:
        return json.dumps({"error": str(e)})

async def main():
    print("Initializing ADK Agent...")
    session_service = InMemorySessionService()
    
    agent = Agent(
        name="PlannerAgent",
        model="gemini-2.5-flash",
        instruction="You are a data science AI. Use tools to analyze the dataset and return a short summary.",
        tools=[run_dataset_profiler]
    )
    
    print("Creating Runner...")
    runner = Runner(agent=agent, session_service=session_service, app_name="KaggleMentor", auto_create_session=True)
    
    print("Running Agent...")
    # Just sending a basic prompt
    from google.genai import types
    msg = types.Content(role='user', parts=[types.Part.from_text(text="Profile the dataset at data/sample.csv and tell me its shape.")])
    async for event in runner.run_async(user_id="test_user", session_id="test_session", new_message=msg):
        # Debugging ADK Events
        if hasattr(event, "content") and event.content:
            for part in event.content.parts:
                if part.text:
                    print("Agent:", part.text, end="")
        elif hasattr(event, "tool_calls") and event.tool_calls:
            for tc in event.tool_calls:
                print(f"\n[Tool Call] {tc.function.name}({tc.function.args})")
        elif hasattr(event, "tool_responses") and event.tool_responses:
            for tr in event.tool_responses:
                print(f"\n[Tool Response] {tr.name} -> {tr.response}")
                
    print("\n\nDone.")

if __name__ == "__main__":
    # Create dummy data
    import os
    if not os.path.exists("data"):
        os.makedirs("data")
    pd.DataFrame({"a": [1,2], "b": [3,4]}).to_csv("data/sample.csv", index=False)
    
    asyncio.run(main())

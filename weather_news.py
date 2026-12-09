
import asyncio
import os

from ddgs import DDGS
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient


def search_weather_news(city: str) -> str:
    """
    Search for today's weather news and weather-related updates
    for the specified city using DuckDuckGo News.
    """
    results = DDGS().news(
        query=f"{city} weather today",
        max_results=5
    )

    return str(results)


city = input("Which city? ")

async def main():

    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing.")

    model_client = OpenAIChatCompletionClient(
        model="gpt-4o-mini",
        api_key=api_key
    )

    try:
        agent = AssistantAgent(
            name="weather_news",
            model_client=model_client,
            tools=[search_weather_news],
            system_message=(
                "You are a weather news assistant. "
                "Use the search_weather_news tool to find current "
                "weather news for the requested city. "
                "Summarize the search results accurately. "
                "Never invent weather information. "
                "Reply in exactly 3 short lines."
            ),
            reflect_on_tool_use=True
        )

        await Console(
            agent.run_stream(
                task=f"Find today's weather news for {city}. "
                     "Use the search tool and provide exactly 3 short lines."
            )
        )

    finally:
        await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())

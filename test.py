# from tools.tavily_tool import tavily_search
# from tools.flight_tool import search_flights
# from backend import run_travel_agent

# # response = tavily_search("fine me best hotel in kolkata")
# # print(response)

# # res = search_flights("Plan a 7 days London trip from Delhi")
# # print(res)


# task = input("Enter your travel query: ")

# response = run_travel_agent(user_input=task, thread_id="test_thread_1")
# print(response["answer"])

import asyncio

from mcp_client import get_all_tools, tavily_mcp_search

if __name__ == "__main__":
    # asyncio.run(tavily_mcp_search("What is the capital of France?"))
    asyncio.run(get_all_tools())

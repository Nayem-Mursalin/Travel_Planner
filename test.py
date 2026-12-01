from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights

# response = tavily_search("fine me best hotel in kolkata")
# print(response)

res = search_flights("Plan a 7 days London trip from Delhi")
print(res)
